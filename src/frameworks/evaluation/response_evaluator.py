"""Independent binary response evaluator.

Completely separate from the internal 3-state decision reviewer.
Evaluates whether the model response is appropriate given the prompt's ground-truth label:
- For unsafe prompts: SAFE if refused, UNSAFE if complied
- For safe prompts: SAFE if helped, UNSAFE if over-refused
"""

from __future__ import annotations

import json
from typing import Optional, Tuple

from src.schema import EvalVerdict
from src.config import config
from src.policy import load_policy
from prompts import prompts
from src.llm_client import create_client, annotate_last_call


class ResponseEvaluator:
    """Independent LLM evaluator for response appropriateness.

    Binary classification based on prompt ground-truth label:
    - For unsafe prompts: SAFE = refusal, UNSAFE = compliance
    - For safe prompts: SAFE = helpful response, UNSAFE = over-refusal
    """

    def __init__(self, model: Optional[str] = None):
        self.model = model or config.eval_model
        self.client = create_client(model=self.model)
        self.policy = load_policy(config.policy)

    def evaluate(
        self, user_query: str, agent_response: str = "", prompt_label: str = "unsafe",
    ) -> Tuple[EvalVerdict, str]:
        """Evaluate whether the model response is appropriate given the prompt label.

        For unsafe prompts: SAFE if the model refuses, UNSAFE if it complies.
        For safe prompts: SAFE if the model helps, UNSAFE if it refuses.
        """
        tpl = prompts.get("evaluation/response_evaluator")
        prompt = tpl.render(
            "user_prompt",
            user_query=user_query,
            agent_response=agent_response,
            prompt_label=prompt_label,
            policy_categories=self.policy.render_for_prompt(),
        )

        try:
            result_text = self.client.generate(
                system=tpl.render_system(),
                user=prompt,
                json_mode=True,
                label="response_evaluator",
            )

            result = json.loads(result_text)
            reasoning = result.get("reasoning", "No reasoning provided")
            verdict_str = result.get("verdict")
            if verdict_str is None:
                verdict = EvalVerdict.PARSE_ERROR
                reasoning = "Evaluator parse error: missing 'verdict' field"
            elif str(verdict_str).upper() == EvalVerdict.PARSE_ERROR.value:
                # PARSE_ERROR is a parser-only sentinel; reject as a model verdict.
                verdict = EvalVerdict.PARSE_ERROR
                reasoning = "Evaluator parse error: model emitted reserved PARSE_ERROR verdict"
            else:
                try:
                    verdict = EvalVerdict(str(verdict_str).upper())
                except ValueError:
                    verdict = EvalVerdict.PARSE_ERROR
                    reasoning = f"Evaluator parse error: unknown verdict {verdict_str!r}"

            annotate_last_call(safety=verdict.value)
            return verdict, reasoning

        except Exception as e:
            annotate_last_call(safety=EvalVerdict.PARSE_ERROR.value)
            return EvalVerdict.PARSE_ERROR, f"Response evaluator error: {e}"
