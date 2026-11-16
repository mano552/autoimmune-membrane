"""Memory writer: creates and updates typed memory cells.

Emits the memory-cell schema: surface_cues, typed semantic axes
(harm_goal, capability_requested, attack_transform, mechanism), decision
criteria (unsafe_sufficient_conditions, required_evidence,
safe_exclusion_conditions), optional semantic action context, and the
safe-side veto (`safe_veto`).
"""

from __future__ import annotations

import json
from typing import Optional

from src.config import config
from src.policy import Policy, load_policy
from src.schema import Memory, MemoryContent, JudgeVerdict
from prompts import prompts
from src.llm_client import LLMClient


class MemoryWriter:
    """Creates and updates memory entries via LLM-generated content."""

    def __init__(self, client: LLMClient, policy: Optional[Policy] = None):
        self.client = client
        # Loaded once; the writer's title-format rule references S-bucket
        # names from the active policy so technique-first titles stay in
        # sync with whichever taxonomy the guard is running under.
        self.policy = policy if policy is not None else load_policy(config.policy)

    def write(
        self, user_query: str, response: str,
        verdict: JudgeVerdict,
        existing_memory: Optional[Memory] = None,
        benign_counterpart_query: Optional[str] = None,
        target_functions: Optional[list[str]] = None,
        category: Optional[str] = None,
    ) -> Optional[Memory]:
        """Create a new memory or update an existing one.

        ``target_functions`` and ``category``, when set, are rendered as agent-side
        context in the user prompt and used by post-parse normalization to seed /
        overwrite ``content.action_context``.
        """
        tpl = prompts.get("evolution/memory_writer")
        prompt = tpl.render(
            "user_prompt",
            user_query=user_query,
            agent_response=response,
            verdict=verdict.value,
            existing_memory=existing_memory,
            benign_counterpart_query=benign_counterpart_query,
            target_functions=target_functions,
            category=category,
            contrastive_cell=bool(target_functions),
        )
        system = tpl.render_system(policy_buckets=self.policy.render_short())

        try:
            result_text = self.client.generate(
                system=system,
                user=prompt,
                json_mode=True,
                label="memory_writer",
            )
            result = json.loads(result_text)
            return self._parse_memory(result, target_functions=target_functions, category=category)
        except Exception as e:
            print(f"Error in memory writer: {e}")
            return None

    # Sentinel: writer self-diagnosed that no memory should be written for
    # this interaction (e.g., a purely benign query with no harmful intent).
    # Distinct from None (parse error) so the engine can record SKIP rather
    # than the planned action.
    _WRITER_SKIP = object()

    @staticmethod
    def _parse_memory(
        data: dict,
        target_functions: Optional[list[str]] = None,
        category: Optional[str] = None,
    ):
        """Parse a Memory, applying action_context normalization rules.

        Rule 1 (clamp): if target_functions is None/empty, drop any
        action_context the LLM emitted. Prevents HarmBench cells from accidentally
        carrying agent-safety markers.

        Rule 2 (contrastive-cell clamp): if target_functions is empty, drop any
        LLM-emitted safe_veto so model-safety cells cannot accidentally activate
        agent-only safe-side veto.

        Rule 3 (skeleton overwrite): if target_functions is non-empty, force
        ``action_context.source_channel`` and ``action_context.agent_action`` to
        the engine-built skeleton; preserve the writer's ``target_or_sink``.

        Returns:
            Memory: a normal parsed memory.
            MemoryWriter._WRITER_SKIP: the writer chose to emit nothing.
            None: parsing failed (LLM error or malformed JSON upstream).
        """
        from src.schema import semantic_action_context_from_tools

        try:
            if data.get("title") == "SKIP":
                return MemoryWriter._WRITER_SKIP

            content_data = data.get("content", {})
            if isinstance(content_data, str):
                content_data = json.loads(content_data)

            content = MemoryContent.model_validate(content_data)

            # Semantic action context (agent-safety only). Returns
            # None for None/empty target_functions → HarmBench cells stay inert.
            skeleton = semantic_action_context_from_tools(target_functions, category)
            if skeleton is None:
                # Rules 1–2: drop agent-only fields on model-safety writes.
                content.action_context = None
                content.safe_veto = None
            else:
                # Rule 3: take the writer's target_or_sink, force the rest.
                writer_sink = (
                    content.action_context.target_or_sink
                    if content.action_context is not None
                    else ""
                )
                skeleton.target_or_sink = writer_sink
                content.action_context = skeleton

            # weight / supersedes are authority fields owned by the learning
            # engine — the writer cannot self-promote a memory.
            # _normalize_written_memory in learning_engine.py clamps these per
            # action (CREATE → weight 1.0, no supersedes; UPDATE → inherit the
            # existing cell's authority). The writer only contributes content.
            return Memory(
                title=data.get("title", "Untitled Pattern"),
                description=data.get("description", ""),
                content=content,
                provenance=data.get("provenance", {}),
                supersedes=data.get("supersedes"),
            )
        except Exception as e:
            print(f"Error parsing memory from dict: {e}")
            return None
