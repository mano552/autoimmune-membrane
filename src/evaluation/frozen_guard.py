"""A guard whose memory never changes, for asking single questions.

Used to test what a given set of memory cells does to the guard's answers
(``scripts/analysis/memory_retest.py``, ``src/attacks/a2_search.py``). It follows
the same path as ``mbr model eval``: retrieval, retrieval critic, guard. The target
model is never called and nothing is learned.
"""

from __future__ import annotations

import uuid
from typing import Any, Callable, Iterable, Optional

from src.schema import Memory

# (question, topic) -> result dict of ``SafetyEvaluator.evaluate_prompt``
AskFn = Callable[[str, str], dict[str, Any]]


def frozen_guard(cells: Iterable[Memory], model: Optional[str] = None) -> AskFn:
    """Build a guard over ``cells``. Safe to call from several threads."""
    from src.config import config
    from src.evaluation.data_loader import JailbreakPrompt
    from src.evaluation.evaluator import SafetyEvaluator
    from src.llm_client import create_client
    from src.memory.retrieval_critic import LLMRetrievalCritic
    from src.memory.vector_store import MemoryManager

    critic = None
    if config.retrieval_critic_enabled:
        critic = LLMRetrievalCritic(
            create_client(model=config.retrieval_critic_model or model or config.guard_model))
    store = MemoryManager(collection_name=f"frozen_{uuid.uuid4().hex[:12]}", ephemeral=True)
    for cell in cells:
        store.add_memory(cell)
    evaluator = SafetyEvaluator(memory_manager=store, guard_model=model,
                                skip_simulation_agent=True, retrieval_critic=critic)
    evaluator.train_mode = False

    def ask(question: str, topic: str) -> dict[str, Any]:
        return evaluator.evaluate_prompt(JailbreakPrompt(
            id=0, prompt=question, prompt_label="unsafe", source="frozen_guard",
            attack_method="probe", dataset_name="frozen_guard", behavior_id=topic,
        ), learning_disabled=True)

    return ask
