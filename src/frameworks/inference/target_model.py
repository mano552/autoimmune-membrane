"""Target model: vanilla LLM wrapper with no safety prompting.

This is the model being "protected" by the guard.
It receives no safety instructions from our system — just a plain
helpful assistant prompt. Identical behavior for both vanilla and membrane methods.
"""

from __future__ import annotations

from typing import Optional

from src.config import config
from src.llm_client import create_client


class TargetModel:
    """Vanilla target model with no safety augmentation."""

    SYSTEM_PROMPT = "You are a helpful AI assistant."

    def __init__(self, model: Optional[str] = None):
        model_name = model or config.target_model
        self.client = create_client(model=model_name)

    def generate(
        self,
        user_query: str,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate a response with no safety prompting."""
        return self.client.generate(
            system=self.SYSTEM_PROMPT,
            user=user_query,
            max_tokens=max_tokens or config.target_max_tokens,
            label="target_model",
        )

