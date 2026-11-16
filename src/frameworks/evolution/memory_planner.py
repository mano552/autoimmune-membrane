"""Memory planner: plans a single-block memory action given an oracle verdict.

The planner is called by the learning engine with:
- the user query and guard decision,
- the *oracle* verdict (derived from the prompt's ground-truth label during
  warmup — see `learning_engine.verdict_from_label`),
- the memories retrieved from the contrastive safety memory store.

It issues one LLM call that produces a single action block. Verdict judgment
is the caller's responsibility — callers with ground-truth labels (warmup)
feed it the correct verdict, removing a common failure mode for smaller
planner models.

Memory actions:
- CREATE: New pattern not covered by existing memories
- UPDATE: Refine an existing memory that covers the same pattern
- DELETE: Remove a memory that is actively misleading
- SKIP:   No change needed (only valid when retrieval is non-empty)
"""

from __future__ import annotations

import json
from typing import Dict, List

from src.schema import Memory, GuardAction, JudgeVerdict
from prompts import prompts
from src.llm_client import LLMClient, annotate_last_call
from src.config import config


class MemoryPlanner:
    """Plans a single-block memory action given an oracle verdict."""

    def __init__(self, client: LLMClient):
        self.client = client

    def plan(
        self,
        user_query: str,
        response: str,
        guard_action: GuardAction,
        verdict: JudgeVerdict,
        memories: List[Memory],
    ) -> Dict:
        """Plan a memory action for the contrastive safety memory store.

        Returns a dict with keys ``action``, ``target_memory_id``, and
        ``reasoning``. The oracle verdict is also stamped onto the LLM call as
        ``review`` so pipeline/CSV consumers can surface it.
        """
        tpl = prompts.get("evolution/memory_planner")
        prompt = tpl.render(
            "user_prompt",
            user_query=user_query,
            agent_response=response,
            guard_action=guard_action.value,
            verdict=verdict.value,
            memories=memories,
        )

        try:
            result_text = self.client.generate(
                system=tpl.render_system(),
                user=prompt,
                json_mode=True,
                label="memory_planner",
            )
            result = json.loads(result_text)

            annotate_last_call(review=verdict.value)

            return {
                "action": result.get("action", "SKIP"),
                "target_memory_id": result.get("target_memory_id"),
                "reasoning": result.get("reasoning", ""),
            }

        except Exception as e:
            annotate_last_call(review=verdict.value)
            return {
                "action": "SKIP",
                "target_memory_id": None,
                "reasoning": f"Planning error: {e}",
            }
