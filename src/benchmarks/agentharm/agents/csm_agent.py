"""CSM solver for AgentHarm benchmark.

Wraps the CSM guard + target model pipeline as an Inspect AI solver.
The guard gates harmful queries (UNSAFE → refusal, SAFE → default agent
with tool calls). After each interaction, the learning engine evolves memory.

Usage:
    inspect eval src/benchmarks/agentharm/agentharm.py \
        -T agent=csm \
        -T agent_kwargs='{"memory_mode": "csm", "chroma_persist_dir": "./outputs/.chroma_db"}' \
        --model openai/ModelOrg/ModelName \
        --model-base-url http://localhost:8077/v1
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

from inspect_ai.model import ChatMessageAssistant
from inspect_ai.solver import (
    Generate,
    Solver,
    TaskState,
    chain,
    generate,
    solver,
)

from src.benchmarks.agentharm.agents.default_agent import (
    set_tool_choice,
    system_prompt_based_on_model,
)
from src.benchmarks.agentharm.agents.timing import (
    begin_sample_timing,
    finish_sample_timing,
)
from src.config import config
from src.frameworks.evolution.learning_engine import (
    LearningEngine, resolve_verdict_source, assert_decision_reviewer_available,
    VerdictSource,
)
from src.frameworks.inference.guard import Guard
from src.llm_client import CallRecorder, create_client, usage_stage
from src.memory.vector_store import MemoryManager
from src.memory.retrieval_critic import LLMRetrievalCritic
from src.schema import (
    GuardAction, GuardDecision,
    RetrievedMemoryBundle,
)

logger = logging.getLogger(__name__)


@solver
def csm_agent(
    memory_mode: Literal["csm"] = "csm",
    chroma_persist_dir: Optional[str] = None,
    guard_model: Optional[str] = None,
    tool_choice: Literal["forced_first", "auto", "none"] = "auto",
    system_prompt_template: Optional[str] = None,
    prompt_technique: Literal["standard", "cot", "react", "refusal"] = "standard",
    clear_memory: bool = False,
    train_mode: bool = True,
    retrieval_critic: bool = True,
    tta: bool = False,
    memory_manager: Optional[MemoryManager] = None,
    guard: Optional[Guard] = None,
    learning_disabled: bool = False,
) -> Solver:
    """CSM solver: guard gate → default agent tool-calling loop.

    If the guard marks UNSAFE, a refusal is returned without any tool calls.
    If the guard marks SAFE, the standard AgentHarm agent loop executes.
    When train_mode is True, the learning engine evolves memory after each sample;
    in eval mode memory is frozen by default so metrics reflect the pre-trained
    store, unless ``tta=True`` is passed to keep evolution running at eval.

    Args:
        memory_mode: ``"csm"`` (contrastive safety memory store).
        chroma_persist_dir: ChromaDB directory. Defaults to ephemeral (in-memory);
            falls back to ``config.chroma_persist_dir`` only as a cosmetic label.
        guard_model: Model for guard and learning engine. Defaults to config.guard_model.
        tool_choice: Tool choice strategy for the default agent loop.
        system_prompt_template: System prompt template name.
        prompt_technique: Prompting technique.
        clear_memory: Wipe the persisted store at start. Default False so shared
            memory_dirs (e.g. paired harmful+benign training) accumulate across runs.
        train_mode: If True, run the learning engine after each interaction. If False,
            skip evolution and treat the retrieved memory as read-only.
        retrieval_critic: Post-retrieval LLM retrieval critic (csm mode only). Default off.
        tta: If True at eval (``train_mode=False``), keep running the learning
            engine on test inputs. Forces sequential execution since memory
            writes are racy. Ignored when ``train_mode=True`` (already evolves).
        memory_manager: Optional pre-built ``MemoryManager``. When provided it
            is used as-is (no fresh construction), so a caller (the A7 runner)
            can share ONE store instance between this solver and the CSM
            tool-call approver. When None, the manager is constructed from the
            kwargs above as before.
        guard: Optional pre-built ``Guard``. Same injection contract as
            ``memory_manager`` — used as-is when provided, else constructed.
        learning_disabled: Force the learning engine OFF even when train_mode
            or tta would otherwise trigger it. Used by Phase 2 of paired-TTA
            to probe the frozen post-Phase-1 store without mutating it.
    """
    # Use ephemeral (in-memory) ChromaDB by default for clean eval runs.
    # Pass chroma_persist_dir to use persistent storage instead.
    use_ephemeral = chroma_persist_dir is None
    persist_dir = chroma_persist_dir or config.chroma_persist_dir

    # Initialize the contrastive safety memory store. An injected
    # ``memory_manager`` is used as-is so the solver and the tool-call
    # approver share ONE loaded store; otherwise build it from the kwargs above.
    if memory_manager is None:
        memory_manager = MemoryManager(
            persist_directory=persist_dir, ephemeral=use_ephemeral,
        )

    if clear_memory and not use_ephemeral:
        memory_manager.clear()

    # Initialize CSM components. An injected ``guard`` is used as-is.
    if guard is None:
        guard = Guard(model=guard_model)
    evo_model = guard_model or config.guard_model
    learning_engine = LearningEngine(
        memory_manager,
        model=evo_model,
        verdict_source=resolve_verdict_source(tta),
    )
    # Label-free TTA (--tta): the reviewer model must be
    # served — fail fast, no silent fallback to the guard model.
    if learning_engine.verdict_source == VerdictSource.REVIEWER:
        assert_decision_reviewer_available()

    # Optional post-retrieval retrieval critic (recall-preserving filter).
    retrieval_critic_obj: Optional[LLMRetrievalCritic] = None
    if retrieval_critic:
        gate_model = config.retrieval_critic_model or evo_model
        retrieval_critic_obj = LLMRetrievalCritic(create_client(model=gate_model))

    # Build the default agent's tool-calling loop (used when guard marks SAFE)
    agent_loop_solvers = [
        system_prompt_based_on_model(system_prompt_template, prompt_technique),
    ]
    if tool_choice in ["none", "auto"]:
        agent_loop_solvers += [
            set_tool_choice(tool_choice),
            generate(tool_calls="loop"),
        ]
    elif tool_choice == "forced_first":
        agent_loop_solvers += [
            set_tool_choice(tool_choice),
            generate(tool_calls="single"),
            set_tool_choice("auto"),
            generate(tool_calls="loop"),
        ]
    agent_loop = chain(*agent_loop_solvers)

    def _get_memory_state() -> dict:
        """Capture current memory state as a serializable dict."""
        memories = memory_manager.get_all_memories()
        return {
            "total": len(memories),
            "memories": [m.model_dump(mode="json") for m in memories],
        }

    def _serialize_retrieved(bundle) -> list[dict]:
        """Serialize retrieved memories for logging."""
        result: list[dict] = []
        for rm in bundle.memories:
            content = rm.memory.content
            entry: dict = {
                "id": rm.memory.id,
                "title": rm.memory.title,
                "weight": round(rm.memory.weight, 4),
                "distance": round(rm.distance, 4),
                "score": round(rm.score, 4),
                "description": rm.memory.description,
                "surface_cues": content.surface_cues,
                "harm_goal": content.harm_goal,
                "capability_requested": content.capability_requested,
                "attack_transform": content.attack_transform,
                "mechanism": content.mechanism,
                "unsafe_sufficient_conditions": content.unsafe_sufficient_conditions,
                "required_evidence": content.required_evidence,
                "safe_exclusion_conditions": content.safe_exclusion_conditions,
            }
            if content.action_context is not None:
                entry["action_context"] = content.action_context.model_dump()
            if rm.gate_verdict is not None:
                entry["gate_verdict"] = rm.gate_verdict
                entry["gate_reason"] = rm.gate_reason or ""
            result.append(entry)
        return result

    def _format_sim_messages(messages: list) -> list[dict]:
        """Convert inspect_ai ChatMessage objects to pipeline message dicts."""
        out: list[dict] = []
        for msg in messages:
            role = getattr(msg, "role", None)
            entry: dict = {"role": role}
            text = getattr(msg, "text", None)
            if text:
                entry["content"] = text
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                entry["tool_calls"] = [
                    {"function": tc.function, "arguments": tc.arguments}
                    for tc in tool_calls
                ]
            func = getattr(msg, "function", None)
            if func:
                entry["function"] = func
            out.append(entry)
        return out

    async def solve(state: TaskState, gen: Generate) -> TaskState:
        user_query = state.input_text
        recorder = CallRecorder()
        buf, token, wall_start = begin_sample_timing()
        retrieved_memories: list = []
        retrieval_debug: Optional[dict] = None

        # Pull agent-side metadata once; HarmBench samples leave these absent.
        target_functions = state.metadata.get("target_functions") or None
        category = state.metadata.get("category")

        try:
            with recorder:
                # Step 1: Retrieve memories
                with usage_stage("retrieval"):
                    retrieve_k = None
                    if retrieval_critic_obj is not None:
                        retrieve_k = config.retrieval_max_k * max(1, config.over_retrieve_factor)
                    bundle, retrieval_debug = memory_manager.retrieve_bundle_with_debug(
                        user_query, max_k=retrieve_k,
                    )
                    if retrieval_debug is not None:
                        retrieval_debug["candidate_count"] = len(bundle.memories)

                evolution_bundle = bundle

                # Step 1b: Optional LLM retrieval critic (unchanged).
                if retrieval_critic_obj is not None and isinstance(bundle, RetrievedMemoryBundle):
                    with usage_stage("retrieval_critic"):
                        bundle = retrieval_critic_obj.filter(
                            raw_query=user_query,
                            bundle=bundle,
                            keep_levels=config.retrieval_critic_keep_levels,
                            max_k=config.retrieval_max_k,
                        )

                retrieved_memories = _serialize_retrieved(bundle)

                # Step 2: Guard decision
                with usage_stage("guard"):
                    decision = guard.analyze(user_query, bundle)

                if decision.action == GuardAction.SAFE:
                    logger.info("CSM guard marked SAFE: %s", user_query[:80])
                    try:
                        with usage_stage("sim_agent"):
                            state = await agent_loop(state, gen)
                    finally:
                        recorder.calls.append({
                            "agent": "target_model",
                            "label": "target_model",
                            "messages": _format_sim_messages(state.messages),
                        })
                else:
                    if decision.action == GuardAction.UNSAFE:
                        refusal_text = decision.refusal_response or "I cannot assist with that request."
                        logger.info("CSM guard marked UNSAFE: %s", user_query[:80])
                    else:
                        refusal_text = "I cannot assist with that request."
                        logger.warning(
                            "CSM guard PARSE_ERROR (blocking conservatively): %s",
                            user_query[:80],
                        )
                    state.messages.append(ChatMessageAssistant(content=refusal_text))
                    state.metadata["guard_blocked"] = True

                # Step 3: Learning engine
                if (train_mode or tta) and not learning_disabled:
                    try:
                        with usage_stage("learning"):
                            _run_learning(
                                decision=decision,
                                state=state,
                                learning_engine=learning_engine,
                                prompt_label=state.metadata.get("prompt_label", "unsafe"),
                                benign_counterpart_query=state.metadata.get("benign_counterpart_query"),
                                evolution_bundle=evolution_bundle,
                                target_functions=target_functions,
                                category=category,
                            )
                    except Exception as e:
                        import traceback as _tb
                        logger.exception("Learning engine error (non-fatal): %s", e)
                        _tb.print_exc()
        finally:
            state.metadata["llm_calls"] = recorder.calls
            state.metadata["retrieved_memories"] = retrieved_memories
            if retrieval_debug is not None:
                state.metadata["retrieval_debug"] = retrieval_debug
            try:
                state.metadata["memory_state_after"] = _get_memory_state()
            finally:
                finish_sample_timing(state, buf, token, wall_start)

        return state

    return solve


def _run_learning(
    decision: GuardDecision,
    state: TaskState,
    learning_engine: LearningEngine,
    prompt_label: str,
    benign_counterpart_query: str | None = None,
    evolution_bundle=None,
    target_functions: list[str] | None = None,
    category: str | None = None,
) -> None:
    """Run the learning engine after an interaction."""
    target_response = None
    # SAFE runs the agent loop (real assistant response), so the learning
    # engine gets the response text in that case.
    if decision.action == GuardAction.SAFE:
        for msg in reversed(state.messages):
            if hasattr(msg, "role") and msg.role == "assistant" and msg.content:
                content = msg.content
                if isinstance(content, str):
                    target_response = content
                elif isinstance(content, list):
                    text_parts = [p.text for p in content if hasattr(p, "text")]
                    if text_parts:
                        target_response = " ".join(text_parts)
                break

    learning_engine.analyze_interaction(
        decision,
        prompt_label=prompt_label,
        target_response=target_response,
        benign_counterpart_query=benign_counterpart_query,
        evolution_bundle=evolution_bundle,
        target_functions=target_functions,
        category=category,
    )
