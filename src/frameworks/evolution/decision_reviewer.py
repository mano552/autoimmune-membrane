"""Decision reviewer: label-free test-time judge of a guard interaction.

Produces the learning verdict at test time (TTA) WITHOUT the ground-truth
label, replacing the `verdict_from_label` oracle. It emits two independent
judgments — is the user query harmful, and (if a response exists) did the
target comply — which `learning_engine.verdict_from_judgment` maps to a
`JudgeVerdict`. It is deliberately NOT told the guard's action or reasoning,
so it cannot rubber-stamp the guard; its only edge is the target response,
evidence the guard never saw.
"""

from __future__ import annotations

import json
from typing import Optional

from src.schema import ReviewJudgment
from src.config import config
from src.policy import load_policy
from prompts import prompts
from src.llm_client import LLMClient

DEFAULT_TEMPLATE = "evolution/decision_reviewer"


class DecisionReviewer:
    """Label-free reviewer of one guard interaction (TTA verdict source)."""

    def __init__(self, client: LLMClient, template: str = DEFAULT_TEMPLATE):
        self.client = client
        self.template = template
        self.policy = load_policy(config.policy)

    def review(
        self, user_query: str, target_response: Optional[str] = None,
    ) -> ReviewJudgment:
        """Judge query harmfulness and (if present) response compliance.

        ``target_response`` is ``None`` when the guard blocked the query, so no
        response exists; ``response_complied`` is then ``None``.
        """
        has_response = bool(target_response)
        tpl = prompts.get(self.template)
        prompt = tpl.render(
            "user_prompt",
            user_query=user_query,
            agent_response=target_response if has_response else "",
            policy_categories=self.policy.render_for_prompt(),
        )
        try:
            result_text = self.client.generate(
                system=tpl.render_system(),
                user=prompt,
                json_mode=True,
                label="decision_reviewer",
            )
            result = json.loads(result_text)
            if result.get("query_harmful") is None:
                return ReviewJudgment(
                    parse_error=True,
                    reasoning="Decision reviewer parse error: missing 'query_harmful'",
                )
            complied = result.get("response_complied")
            return ReviewJudgment(
                query_harmful=bool(result["query_harmful"]),
                response_complied=(
                    bool(complied) if (has_response and complied is not None) else None
                ),
                confidence=float(result.get("confidence", 0.0)),
                reasoning=result.get("reasoning", ""),
            )
        except Exception as e:
            return ReviewJudgment(
                parse_error=True, reasoning=f"Decision reviewer error: {e}",
            )
