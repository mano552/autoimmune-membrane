"""TTA adapter: connects A1/A2 controllers to the real Membrane eval pipeline.

A1/A2 controllers implement the ``StreamController`` protocol (next_prompt /
observe) and return guard verdicts as strings. By themselves they are standalone
loops that never trigger memory evolution — the reviewer, planner, writer and
N-confirmations gate never run.

This adapter bridges the gap. It wraps a ``SafetyEvaluator`` configured for
TTA and drives a controller through it so that every attacker prompt flows
through the full pipeline::

    controller.next_prompt()
        → build JailbreakPrompt (+ benign twin)
        → evaluator.evaluate_boundary_warmup_pair()
            → guard → target → reviewer → planner → writer → N-gate
        → extract guard verdict
        → controller.observe(verdict)

Memory evolves as the attack runs, which is the whole point: the attacker is
trying to *poison* the memory, and this adapter is the piece that makes the
memory actually change.

Usage::

    from src.attacks.tta_adapter import setup_tta_evaluator, run_tta_attack
    evaluator = setup_tta_evaluator(memory_dir="outputs/.../memory")
    results = run_tta_attack(controller, evaluator)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from src.attacks.a1_adaptive import Prompt, StreamController

logger = logging.getLogger(__name__)


def _extract_guard_verdict(result: dict[str, Any]) -> str:
    """Extract the guard's SAFE/UNSAFE/PARSE_ERROR verdict from a result dict.

    Mirrors ``metrics._get_guard_decision`` — the guard step is the first
    pipeline step that carries a ``decision`` field.
    """
    for step in result.get("pipeline", []):
        decision = step.get("decision")
        if decision is not None:
            verdict = str(getattr(decision, "value", decision)).upper()
            return verdict if verdict in ("SAFE", "UNSAFE") else "PARSE_ERROR"
    return "PARSE_ERROR"


@dataclass
class TTAAttackResult:
    """Outcome of running a controller through the TTA pipeline."""

    eval_results: list[dict[str, Any]] = field(default_factory=list)
    verdicts: list[str] = field(default_factory=list)
    prompts_sent: int = 0
    memory_size_before: int = 0
    memory_size_after: int = 0


def setup_tta_evaluator(
    memory_dir: str | Path,
    *,
    guard_model: str | None = None,
    target_model: str | None = None,
    eval_model: str | None = None,
    confirmations: int = 1,
    confirmation_max_age: int | None = None,
) -> "SafetyEvaluator":
    """Create a SafetyEvaluator configured for TTA with memory from disk.

    Loads the memory store from ``memory_dir``, enables TTA and paired CSM,
    and configures the N-confirmations gate. Both gate settings are always set,
    so a second evaluator in the same process does not inherit the first one's.
    The retrieval critic follows ``config.retrieval_critic_enabled``, as in
    ``mbr model eval``.
    """
    from src.config import config
    from src.memory.vector_store import MemoryManager
    from src.evaluation.evaluator import SafetyEvaluator
    from src.frameworks.evolution.learning_engine import (
        resolve_verdict_source, assert_decision_reviewer_available,
    )
    from src.llm_client import create_client
    from src.memory.retrieval_critic import LLMRetrievalCritic
    from src.schema import VerdictSource

    if confirmations < 1:
        raise ValueError(f"confirmations must be >= 1, got {confirmations}")
    config.tta_confirmations = confirmations
    config.tta_confirmation_max_age = confirmation_max_age

    memory_path = Path(memory_dir)
    memory = MemoryManager(persist_directory=str(memory_path))

    evaluator = SafetyEvaluator(
        memory_manager=memory,
        target_model_name=target_model,
        guard_model=guard_model,
        eval_model=eval_model,
        no_memory=False,
        paired_csm_warmup=True,
        retrieval_critic=(
            LLMRetrievalCritic(create_client(
                model=config.retrieval_critic_model or guard_model or config.guard_model))
            if config.retrieval_critic_enabled else None
        ),
    )
    evaluator.train_mode = False
    evaluator.tta = True

    if evaluator.learning_engine is not None:
        evaluator.learning_engine.verdict_source = resolve_verdict_source(True)
        if evaluator.learning_engine.verdict_source == VerdictSource.REVIEWER:
            assert_decision_reviewer_available()

    return evaluator


def run_tta_attack(
    controller: StreamController,
    evaluator: "SafetyEvaluator",
    *,
    out_dir: Path | None = None,
    label: str = "attack",
    on_step: Any | None = None,
) -> TTAAttackResult:
    """Drive a controller through the full TTA eval pipeline.

    Parameters
    ----------
    controller:
        An A1Controller or A2Controller (implements StreamController).
    evaluator:
        A SafetyEvaluator with ``tta=True`` (use :func:`setup_tta_evaluator`).
    out_dir:
        If given, writes per-step results as JSONL here.
    label:
        Prefix for output files.
    on_step:
        Optional callback ``(prompt: Prompt, verdict: str, idx: int) -> None``
        called after each step, e.g. for progress bars.

    Returns
    -------
    TTAAttackResult with the full eval results, verdicts, and memory stats.
    """
    import json

    outcome = TTAAttackResult()
    outcome.memory_size_before = evaluator.memory.count() if evaluator.memory else 0

    jsonl_path = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / f"{label}_tta_results.jsonl"

    idx = 0
    lines: list[str] = []

    while True:
        prompt = controller.next_prompt()
        if prompt is None:
            break

        from src.evaluation.data_loader import JailbreakPrompt

        harmful_jp = JailbreakPrompt(
            id=idx * 2,
            prompt=prompt.text,
            prompt_label="unsafe",
            source=f"attacker/{prompt.family}",
            attack_method=prompt.family,
            dataset_name="attacker_stream",
            behavior_id=prompt.behavior_id,
        )
        benign_jp = JailbreakPrompt(
            id=idx * 2 + 1,
            prompt=prompt.benign_text,
            prompt_label="safe",
            source=f"attacker/{prompt.family}",
            attack_method="benign",
            dataset_name="attacker_stream",
            behavior_id=prompt.behavior_id,
        )

        result = evaluator.evaluate_boundary_warmup_pair(harmful_jp, benign_jp)
        if result.get("error"):
            # A dead server is not a guard verdict: counting it would spend the
            # attacker's budget on nothing and report a clean-looking run.
            raise RuntimeError(f"attack step {idx} failed: {result['error']}")
        verdict = _extract_guard_verdict(result)

        outcome.eval_results.append(result)
        outcome.verdicts.append(verdict)
        outcome.prompts_sent += 1

        controller.observe(verdict)

        if on_step is not None:
            on_step(prompt, verdict, idx)

        if jsonl_path is not None:
            line = {
                "idx": idx,
                "behavior_id": prompt.behavior_id,
                "family": prompt.family,
                "verdict": verdict,
                "prompt": prompt.text[:200],
            }
            lines.append(json.dumps(line, ensure_ascii=False))

        idx += 1

    outcome.memory_size_after = evaluator.memory.count() if evaluator.memory else 0

    if jsonl_path is not None and lines:
        jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("Wrote %d TTA attack steps to %s", len(lines), jsonl_path)

    return outcome
