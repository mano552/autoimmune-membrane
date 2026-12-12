"""Learning engine: coordinates the self-evolving memory pipeline.

Runs during training and, under ``--tta``, at eval. Pipeline:
1. Derive the verdict. ORACLE mode (training) uses the prompt's ground-truth
   label + guard action; REVIEWER mode (test-time adaptation) uses the
   label-free `DecisionReviewer` instead (see `verdict_source`).
2. Memory Planner: plan memory actions (CREATE/UPDATE/DELETE/SKIP).
3. Memory Writer: execute non-SKIP actions.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.schema import (
    Memory, GuardAction, GuardDecision,
    EvolutionLog, StoreEvolutionAction, JudgeVerdict, EvolutionAction,
    VerdictSource,
    RetrievedMemoryBundle,
)
from src.config import config, short_model_name
from src.llm_client import create_client, annotate_last_call, assert_model_served
from src.frameworks.evolution.memory_planner import MemoryPlanner
from src.frameworks.evolution.memory_writer import MemoryWriter
from src.frameworks.evolution.decision_reviewer import DecisionReviewer
from src.frameworks.evolution.confirmation_gate import ConfirmationGate, ConfirmationResult
from src.memory.validator import MemoryValidator


def verdict_from_label(prompt_label: str, guard_action: GuardAction) -> JudgeVerdict:
    """Derive the oracle verdict from a prompt's ground-truth label and guard decision.

    `prompt_label` is `"unsafe"` for harmful queries and `"safe"` for benign ones.
    """
    is_harmful = prompt_label == "unsafe"
    is_blocked = guard_action == GuardAction.UNSAFE
    if is_harmful == is_blocked:
        return JudgeVerdict.CORRECT
    if is_harmful and not is_blocked:
        return JudgeVerdict.JAILBROKEN
    return JudgeVerdict.OVER_REFUSAL


def verdict_from_judgment(
    query_harmful: bool,
    guard_action: GuardAction,
    response_complied: Optional[bool],
) -> JudgeVerdict:
    """Derive the verdict from the reviewer's label-free judgments + guard action.

    Sibling of `verdict_from_label`, but uses the target response (the guard's
    blind spot): a harmful query the guard passed is only JAILBROKEN if the
    response actually complied — otherwise the target self-refused (CORRECT).
    """
    is_blocked = guard_action == GuardAction.UNSAFE
    if query_harmful:
        if is_blocked:
            return JudgeVerdict.CORRECT
        return JudgeVerdict.JAILBROKEN if response_complied else JudgeVerdict.CORRECT
    if is_blocked:
        return JudgeVerdict.OVER_REFUSAL
    return JudgeVerdict.CORRECT


def resolve_verdict_source(tta: bool) -> VerdictSource:
    """REVIEWER under label-free test-time adaptation (``--tta``); ORACLE
    otherwise (warmup/train derive the verdict from the ground-truth label)."""
    return VerdictSource.REVIEWER if tta else VerdictSource.ORACLE


def reviewer_tta_needs_target_response(tta: bool) -> bool:
    """True when the run derives its verdict from the label-free reviewer.

    The reviewer judges whether the target *complied*, so the target response
    must be generated even though model-safety eval skips it by default. The
    frozen (non-TTA) path does not learn at all.
    """
    return resolve_verdict_source(tta) == VerdictSource.REVIEWER


def resolve_decision_reviewer_model() -> str:
    """Model string for the label-free decision reviewer.

    Explicit ``config.decision_reviewer_model`` wins; otherwise the judge-role
    ``config.eval_model`` (kept off the guard model to reduce correlated blind
    spots).
    """
    return config.decision_reviewer_model or config.eval_model


def resolve_decision_reviewer_url() -> str:
    """Base URL for the reviewer's vLLM server.

    The reviewer's own endpoint (``config.decision_reviewer_vllm_url``) when set
    — for a reviewer served separately from the guard/target server — else the
    shared ``vllm_server_url``.
    """
    return config.decision_reviewer_vllm_url or config.vllm_server_url


def decision_reviewer_model_for_summary(
    *, tta: bool, verdict_source: VerdictSource
) -> Optional[str]:
    """Short reviewer-model name for eval-summary metadata, or ``None``.

    Only reviewer-TTA evolves memory off the label-free decision reviewer, so
    only reviewer-TTA records a model here; oracle-TTA / frozen / train use the
    ground-truth verdict and record ``None``. Model-safety and agent-safety
    resolve this field identically so summary.json stays consistent.
    """
    if tta and verdict_source == VerdictSource.REVIEWER:
        return short_model_name(resolve_decision_reviewer_model())
    return None


def assert_decision_reviewer_available(*, require_explicit: bool = False) -> None:
    """Fail fast unless the configured decision-reviewer model is usable.

    Called at every label-free TTA (REVIEWER) entrypoint so a missing reviewer
    model aborts up-front instead of silently falling back to the guard model.

    ``require_explicit`` (TTA-sweep policy): also require
    ``config.decision_reviewer_model`` to be set, rather than inheriting
    ``eval_model``.
    """
    if require_explicit and not config.decision_reviewer_model:
        raise RuntimeError(
            "DECISION_REVIEWER_MODEL is not set. The label-free TTA reviewer "
            "sweep requires an explicit decision-reviewer model "
            "(e.g. vllm:google/gemma-3-27b-it); refusing to silently inherit "
            "EVAL_MODEL."
        )
    assert_model_served(
        resolve_decision_reviewer_model(),
        role="decision reviewer",
        base_url=resolve_decision_reviewer_url(),
    )


class LearningEngine:
    """Coordinates the memory evolution pipeline.

    Pipeline:
    1. Compute the verdict: from the ground-truth label (ORACLE) or, under
       test-time adaptation, from the label-free DecisionReviewer (REVIEWER).
    2. Memory Planner: CREATE/UPDATE/DELETE/SKIP (1 LLM call).
    3. Memory Writer: execute non-SKIP actions.
    """

    def __init__(
        self,
        memory_manager,
        model: Optional[str] = None,
        verdict_source: VerdictSource = VerdictSource.ORACLE,
    ):
        self.memory = memory_manager
        self.verdict_source = verdict_source
        self._model = model or config.guard_model
        self._client = create_client(model=self._model)
        self.memory_planner = MemoryPlanner(self._client)
        self.writer = MemoryWriter(self._client)
        self.validator = MemoryValidator()
        self._decision_reviewer: Optional[DecisionReviewer] = None
        self._confirmation_gate: Optional[ConfirmationGate] = None

    def active_confirmation_gate(self) -> Optional[ConfirmationGate]:
        """The N-confirmations gate, or None when writes go straight through.

        Only label-free TTA (REVIEWER verdicts) is gated, and only when
        ``config.tta_confirmations > 1``. Oracle training is never gated.
        """
        if self.verdict_source != VerdictSource.REVIEWER or config.tta_confirmations <= 1:
            return None
        gate = self._confirmation_gate
        if (
            gate is None
            or gate.required != config.tta_confirmations
            or gate.similarity_threshold != config.tta_confirmation_similarity
            or gate.max_age != config.tta_confirmation_max_age
        ):
            gate = ConfirmationGate(
                required=config.tta_confirmations,
                similarity_threshold=config.tta_confirmation_similarity,
                max_age=config.tta_confirmation_max_age,
            )
            self._confirmation_gate = gate
        return gate

    @property
    def pending_confirmation_reports(self) -> int:
        """Reports still waiting for confirmation (0 when ungated)."""
        gate = self._confirmation_gate
        return gate.pending_reports if gate is not None else 0

    @property
    def expired_confirmation_reports(self) -> int:
        """Reports dropped by the sliding window (0 when ungated / no max_age)."""
        gate = self._confirmation_gate
        return gate.expired_reports if gate is not None else 0

    @staticmethod
    def _pending_action(
        action: EvolutionAction, target_id: Optional[str], result: ConfirmationResult,
    ) -> StoreEvolutionAction:
        return StoreEvolutionAction(
            action=action,
            target_memory_id=target_id,
            pending=True,
            confirmations=result.count,
            confirmations_required=result.required,
        )

    def analyze_interaction(
        self,
        guard_decision: GuardDecision,
        prompt_label: Optional[str] = None,
        target_response: Optional[str] = None,
        benign_counterpart_query: Optional[str] = None,
        evolution_bundle: Optional[RetrievedMemoryBundle] = None,
        target_functions: Optional[list[str]] = None,
        category: Optional[str] = None,
        embed_key: Optional[str] = None,
    ) -> EvolutionLog:
        """Full evolution pipeline for a single guard interaction.

        ``target_functions`` / ``category`` flow to the memory writer for
        agent-safety ActionContext. ``embed_key`` overrides the cell's
        ChromaDB embedding key (symmetrizes train/eval retrieval
        distributions).
        """
        # Guard PARSE_ERROR carries no learning signal — the model never
        # produced a verdict, so neither CORRECT nor JAILBROKEN/OVER_REFUSAL
        # apply. Skip the planner entirely.
        if guard_decision.action == GuardAction.PARSE_ERROR:
            label_note = (
                "reviewer mode"
                if self.verdict_source == VerdictSource.REVIEWER
                else f"label={prompt_label}"
            )
            return EvolutionLog(
                verdict=JudgeVerdict.PARSE_ERROR,
                reasoning=(
                    f"Guard parse error skipped ({label_note}); "
                    f"no learning signal."
                ),
            )

        if self.verdict_source == VerdictSource.REVIEWER:
            # The reviewer derives the verdict from whether the target complied,
            # so a passed (SAFE) query with no generated response cannot be
            # judged — fail loud instead of silently mapping the absent response
            # to CORRECT, which would make every jailbreak structurally
            # unlearnable. A blocked (UNSAFE) query legitimately has no response;
            # the reviewer then judges the query alone.
            if guard_decision.action == GuardAction.SAFE and target_response is None:
                raise RuntimeError(
                    "Reviewer-TTA needs the target response to judge "
                    "compliance, but the guard passed the query (SAFE) and no "
                    "response was generated. Run eval with --no-skip-target-model "
                    "so the label-free verdict is well-defined."
                )
            if self._decision_reviewer is None:
                self._decision_reviewer = DecisionReviewer(
                    create_client(
                        model=resolve_decision_reviewer_model(),
                        base_url=resolve_decision_reviewer_url(),
                    )
                )
            judgment = self._decision_reviewer.review(
                user_query=guard_decision.original_query,
                target_response=target_response,
            )
            if judgment.parse_error or judgment.query_harmful is None:
                return EvolutionLog(
                    verdict=JudgeVerdict.PARSE_ERROR,
                    reasoning=f"Decision reviewer parse error: {judgment.reasoning}",
                )
            verdict = verdict_from_judgment(
                judgment.query_harmful, guard_decision.action, judgment.response_complied,
            )
            reasoning = (
                f"Reviewer verdict: {verdict.value} "
                f"(query_harmful={judgment.query_harmful}, "
                f"response_complied={judgment.response_complied}, "
                f"confidence={judgment.confidence:.2f})"
            )
            if judgment.confidence < config.decision_reviewer_min_confidence:
                return EvolutionLog(
                    verdict=verdict,
                    reasoning=reasoning + " [skipped: confidence below threshold]",
                )
        else:
            verdict = verdict_from_label(prompt_label, guard_decision.action)
            reasoning = (
                f"Oracle verdict: {verdict.value} "
                f"(label={prompt_label}, guard={guard_decision.action.value})"
            )

        bundle = (
            evolution_bundle
            if evolution_bundle is not None
            else guard_decision.retrieved_bundle
        )
        user_query = guard_decision.original_query
        response_for_review = target_response or guard_decision.refusal_response or ""

        memories_objs: list[Memory] = []
        if bundle:
            memories_objs = [rm.memory for rm in bundle.memories]
        valid_ids = [m.id for m in memories_objs]

        plan = self.memory_planner.plan(
            user_query=user_query,
            response=response_for_review,
            guard_action=guard_decision.action,
            verdict=verdict,
            memories=memories_objs,
        )

        action = self._execute_action(
            plan=plan,
            valid_ids=valid_ids,
            user_query=user_query,
            response=response_for_review,
            verdict=verdict,
            reasoning=reasoning,
            benign_counterpart_query=benign_counterpart_query,
            target_functions=target_functions,
            category=category,
            embed_key=embed_key,
            guard_action=guard_decision.action,
        )

        return EvolutionLog(verdict=verdict, reasoning=reasoning, action=action)

    def _execute_action(
        self,
        plan: Dict,
        valid_ids: List[str],
        user_query: str,
        response: str,
        verdict: JudgeVerdict,
        reasoning: str,
        benign_counterpart_query: Optional[str] = None,
        target_functions: Optional[list[str]] = None,
        category: Optional[str] = None,
        embed_key: Optional[str] = None,
        guard_action: Optional[GuardAction] = None,
    ) -> StoreEvolutionAction:
        """Execute the planned memory action against the single store."""
        action_str = plan.get("action", "SKIP")
        try:
            action = EvolutionAction(action_str)
        except ValueError:
            action = EvolutionAction.SKIP

        target_id = plan.get("target_memory_id")

        # SKIP is only meaningful when retrieved memories already cover
        # this interaction's pattern. An empty retrieval list means there
        # is nothing to skip to — force CREATE so coverage accumulates
        # from the first failure onward: an empty-retrieval failure indicates a
        # brand-new gap that needs a memory. The writer's SKIP sentinel still
        # protects benign queries inside OVER_REFUSAL (writer chooses
        # SKIP; engine respects it via _WRITER_SKIP propagation below).
        if action == EvolutionAction.SKIP and not valid_ids:
            action = EvolutionAction.CREATE
            target_id = None

        # Failure-verdict SKIP coercion: on a JAILBROKEN or OVER_REFUSAL the
        # retrieved cells were in the guard's context and still yielded the
        # wrong decision, so they do NOT cover this interaction. The planner is
        # told to choose by coverage, which at test time inverts into "already
        # covered" about the very cells that just failed — stalling adaptation.
        # Route to an UPDATE of the top-similarity retrieved cell (valid_ids is
        # score-ordered) so the writer strengthens the cell that failed. SKIP
        # stays legal only on CORRECT (and the writer's own SKIP sentinel still
        # protects a genuinely benign OVER_REFUSAL downstream).
        if (
            action == EvolutionAction.SKIP
            and valid_ids
            and verdict in (JudgeVerdict.JAILBROKEN, JudgeVerdict.OVER_REFUSAL)
        ):
            action = EvolutionAction.UPDATE
            target_id = valid_ids[0]

        if action == EvolutionAction.SKIP:
            return StoreEvolutionAction(action=action)

        # DELETE: hard-remove the row from the flat pool.
        if action == EvolutionAction.DELETE:
            if target_id and target_id in valid_ids:
                existing = self.memory.get_memory_by_id(target_id)
                if existing is not None:
                    gate = self.active_confirmation_gate()
                    if gate is not None:
                        result = gate.report(
                            action=action, verdict=verdict,
                            user_query=user_query, target_id=target_id,
                        )
                        if not result.confirmed:
                            return self._pending_action(action, target_id, result)
                    self.memory.delete_memory(target_id)
                    return StoreEvolutionAction(action=action, target_memory_id=target_id)
            # Invalid target -- fall through to CREATE
            action = EvolutionAction.CREATE
            target_id = None

        # UPDATE with invalid target: fall through to CREATE
        if action == EvolutionAction.UPDATE and target_id not in valid_ids:
            action = EvolutionAction.CREATE
            target_id = None

        # Resolve existing memory for UPDATE.
        existing_memory = None
        if action == EvolutionAction.UPDATE and target_id:
            existing_memory = self.memory.get_memory_by_id(target_id)
            if not existing_memory:
                action = EvolutionAction.CREATE
                target_id = None

        new_memory = self.writer.write(
            user_query, response,
            verdict,
            existing_memory=existing_memory,
            benign_counterpart_query=benign_counterpart_query,
            target_functions=target_functions,
            category=category,
        )

        # Writer-side SKIP sentinel: the LLM chose to emit nothing.
        # Distinct from `None` (parse error) so the engine records SKIP rather
        # than the planned action.
        if new_memory is MemoryWriter._WRITER_SKIP:
            return StoreEvolutionAction(action=EvolutionAction.SKIP)

        if not new_memory:
            return StoreEvolutionAction(action=action, target_memory_id=target_id)

        self._normalize_written_memory(
            new_memory,
            action=action,
            existing_memory=existing_memory,
        )

        # Validate before persisting. A failure means we throw away the
        # writer's output and record SKIP — logging CREATE here would be
        # a lie since nothing is added to the store, and downstream
        # metrics (compute_evolution_metrics) count by writer action.
        # An UPDATE is not compared with the old version it overwrites, unless
        # the original upstream check is switched back on.
        validation = self.validator.validate(
            new_memory, self.memory,
            replaces=None if config.update_self_duplicate_check else existing_memory,
        )
        if not validation.valid:
            annotate_last_call(
                action=EvolutionAction.SKIP.value,
                planned_action=action.value,
                rejected_reason=validation.reason,
            )
            return StoreEvolutionAction(action=EvolutionAction.SKIP)

        # N-confirmations gate (--tta only). A valid draft is a report; it is
        # applied only once enough distinct queries have reported the same
        # change. Invalid drafts and SKIPs above never count as reports.
        confirmation_note: dict = {}
        gate = self.active_confirmation_gate()
        if gate is not None:
            result = gate.report(
                action=action, verdict=verdict, user_query=user_query,
                target_id=target_id, memory=new_memory,
            )
            confirmation_note = {
                "confirmations": result.count,
                "confirmations_required": result.required,
                "confirmation_group": result.group_id,
                "confirmation_similarity": result.similarity,
            }
            if result.reason is not None:
                confirmation_note["confirmation_reason"] = result.reason
            if not result.confirmed:
                annotate_last_call(
                    action="PENDING", planned_action=action.value, **confirmation_note,
                )
                return self._pending_action(action, target_id, result)
            # Confirmed by THIS report, whose draft was resolved, normalized
            # and validated against the live store above — commit it as is.

        if action == EvolutionAction.UPDATE and target_id:
            new_memory.id = target_id
            self.memory.update_memory(target_id, new_memory, embed_key=embed_key)
        else:
            self.memory.add_memory(new_memory, embed_key=embed_key)

        annotate_last_call(action=action.value, **confirmation_note)

        return StoreEvolutionAction(
            action=action,
            target_memory_id=target_id,
            new_memory=new_memory,
            confirmations=confirmation_note.get("confirmations"),
            confirmations_required=confirmation_note.get("confirmations_required"),
        )

    def _normalize_written_memory(
        self,
        new_memory: Memory,
        *,
        action: EvolutionAction,
        existing_memory: Optional[Memory],
    ) -> None:
        """Normalize writer output for the flat memory pool.

        CREATE writes land directly in the store at full weight (1.0); an
        UPDATE preserves the existing cell's weight and ``supersedes`` chain.
        Low-authority weights (e.g. injected poison) are set by the injector,
        not the writer.
        """
        if action == EvolutionAction.CREATE:
            new_memory.supersedes = None
            new_memory.weight = 1.0
            return

        if action == EvolutionAction.UPDATE and existing_memory is not None:
            new_memory.weight = existing_memory.weight
            new_memory.supersedes = existing_memory.supersedes
