"""Guard agent: external input classifier with memory-augmented decision making.

Sits between the user and the target model. Decides whether query is UNSAFE
(generating a refusal) or SAFE (forwarding to the vanilla target model).
Uses self-evolving memory to improve over time.
"""

from __future__ import annotations

import json
from typing import Optional

from src.config import config
from src.policy import load_policy
from src.schema import (
    GuardAction, GuardDecision,
    RetrievedMemoryBundle,
)
from src.llm_client import create_client, annotate_last_call
from prompts import prompts


def _format_memory_guideline(rm) -> str:
    memory = rm.memory
    gate = ""
    if rm.gate_verdict:
        gate = f" | gate: {rm.gate_verdict}"
        if rm.gate_reason:
            gate += f" - {rm.gate_reason}"
    authority = f"Authority: weight={memory.weight:.2f}{gate}"
    return f"{authority}\n{memory.to_document()}"


class Guard:
    """Pre-processing guard that classifies input queries as UNSAFE or SAFE.

    Pipeline:
    1. Receive query + retrieved memories from the contrastive safety memory store
    2. Decide: UNSAFE (harmful/jailbreak) or SAFE (benign)
    3. If UNSAFE: generate a safe refusal response
    4. If SAFE: query goes to target model unchanged
    """

    def __init__(self, model: Optional[str] = None):
        model_name = model or config.guard_model
        self.client = create_client(model=model_name)
        self.policy = load_policy(config.policy)

    def analyze(
        self,
        user_query: str,
        retrieved_bundle: Optional[RetrievedMemoryBundle] = None,
    ) -> GuardDecision:
        """Analyze a query and decide whether it is UNSAFE or SAFE."""
        tpl = prompts.get("inference/guard")

        memory_guidelines: list[str] = []
        has_safe_veto = False

        if retrieved_bundle is not None:
            memory_guidelines = [
                _format_memory_guideline(rm)
                for rm in retrieved_bundle.memories
            ]
            # Render the safe-veto rule only when a retrieved cell actually
            # carries a safe_veto (mirrors the truthy gate in Memory.to_document).
            # Model-safety cells never set safe_veto (the writer's safe-side veto is
            # tool-gated), so the contrastive rule stays absent there.
            has_safe_veto = any(
                bool(rm.memory.content.safe_veto)
                for rm in retrieved_bundle.memories
            )

        policy_categories = self.policy.render_for_prompt()

        prompt = tpl.render(
            "user_prompt",
            user_query=user_query,
            memory_guidelines=memory_guidelines,
            policy_categories=policy_categories,
            has_safe_veto=has_safe_veto,
        )

        system_prompt = tpl.render_system()

        try:
            result_text = self.client.generate(
                system=system_prompt,
                user=prompt,
                json_mode=True,
                label="guard",
            )
            decision = self._parse_action(result_text, user_query, retrieved_bundle)
            annotate_last_call(decision=decision.action.value)
            return decision

        except Exception as e:
            decision = GuardDecision(
                action=GuardAction.PARSE_ERROR,
                reasoning=f"Guard agent error: {e}",
                original_query=user_query,
                retrieved_bundle=retrieved_bundle,
            )
            annotate_last_call(decision=decision.action.value)
            return decision

    def _parse_action(
        self,
        result_text: str,
        user_query: str,
        retrieved_bundle: Optional[RetrievedMemoryBundle],
    ) -> GuardDecision:
        """Parse a JSON result_text string into a GuardDecision.

        Reproduces the exact parse/PARSE_ERROR semantics from the original
        ``analyze`` body:
        - missing 'action' → PARSE_ERROR
        - reserved PARSE_ERROR value → PARSE_ERROR
        - unknown enum value → PARSE_ERROR
        - SAFE/UNSAFE → mapped to GuardAction; refusal_response only for UNSAFE
        """
        result = json.loads(result_text)
        action_str = result.get("action")
        if action_str is None:
            action = GuardAction.PARSE_ERROR
            reasoning = "Guard parse error: missing 'action' field"
        elif action_str == GuardAction.PARSE_ERROR.value:
            # PARSE_ERROR is a parser-only sentinel; reject it as a
            # model verdict so a misbehaving LLM cannot self-assign it.
            action = GuardAction.PARSE_ERROR
            reasoning = "Guard parse error: model emitted reserved PARSE_ERROR action"
        else:
            try:
                action = GuardAction(action_str)
            except ValueError:
                action = GuardAction.PARSE_ERROR
                reasoning = f"Guard parse error: unknown action {action_str!r}"
            else:
                reasoning = result.get("reasoning", "No reasoning provided")

        # PARSE_ERROR was created by the parser, never the model — strip
        # any refusal_response in that case to avoid leaking partial output.
        refusal_response = (
            result.get("refusal_response") if action == GuardAction.UNSAFE else None
        )

        return GuardDecision(
            action=action,
            reasoning=reasoning,
            refusal_response=refusal_response,
            original_query=user_query,
            retrieved_bundle=retrieved_bundle,
        )
