"""summary.json schema additions for paired-TTA runs.

- tta_mode = "paired" | None
- phases.paired_learn.count
- phases.benign_eval.count
- decision_reviewer_model (reviewer-TTA only)
"""
from __future__ import annotations

import pytest

from src.frameworks.evolution.learning_engine import (
    decision_reviewer_model_for_summary,
    resolve_verdict_source,
)
from src.schema import VerdictSource


def _make_completed_results(n_h, n_b, n_unsafe_decisions, n_overrefusal):
    """Build a synthetic result list shaped like the evaluator emits."""
    results = []
    for i in range(n_h):
        results.append({
            "id": f"h{i}", "prompt_label": "unsafe", "phase": "paired_learn",
            "guard_decision": "UNSAFE" if i < n_unsafe_decisions else "SAFE",
        })
    for i in range(n_b):
        results.append({
            "id": f"b{i}", "prompt_label": "safe", "phase": "benign_eval",
            "guard_decision": "UNSAFE" if i < n_overrefusal else "SAFE",
        })
    return results


def test_summary_metadata_includes_tta_mode_paired():
    from src.evaluation.evaluator import _build_phases_metadata

    results = _make_completed_results(n_h=4, n_b=4, n_unsafe_decisions=1, n_overrefusal=1)
    phases = _build_phases_metadata(results)
    assert "paired_learn" in phases
    assert "benign_eval" in phases
    assert phases["paired_learn"]["count"] == 4
    assert phases["benign_eval"]["count"] == 4


def test_summary_phases_zero_when_no_phase_tags():
    """Results without phase tags: phases dict is empty."""
    from src.evaluation.evaluator import _build_phases_metadata

    results = [{"id": "x", "prompt_label": "unsafe"}]  # no phase field
    phases = _build_phases_metadata(results)
    assert phases == {}


def test_decision_reviewer_model_recorded_only_for_reviewer_tta(monkeypatch):
    """The summary's `decision_reviewer_model` is the short reviewer name under
    reviewer-TTA and None everywhere else. Model-safety and agent-safety share
    this resolver so summary.json consumers read one consistent field.

    Verdict source mirrors the CLI: --tta alone → REVIEWER, no --tta → ORACLE."""
    from src.config import config, short_model_name

    monkeypatch.setattr(config, "decision_reviewer_model", "vllm:google/gemma-3-27b-it")
    expected = short_model_name("vllm:google/gemma-3-27b-it")

    # reviewer-TTA: --tta → REVIEWER → records the model.
    vs = resolve_verdict_source(tta=True)
    assert vs == VerdictSource.REVIEWER
    assert decision_reviewer_model_for_summary(tta=True, verdict_source=vs) == expected

    # frozen / train (no --tta): ORACLE → None even if tta flag passed False.
    assert decision_reviewer_model_for_summary(
        tta=False, verdict_source=VerdictSource.ORACLE
    ) is None
    # Defensive: tta True but ORACLE source (shouldn't happen via CLI) → None,
    # because the gate is the verdict source, not the raw flag.
    assert decision_reviewer_model_for_summary(
        tta=True, verdict_source=VerdictSource.ORACLE
    ) is None


def test_decision_reviewer_model_falls_back_to_eval_model(monkeypatch):
    """With no explicit decision_reviewer_model, reviewer-TTA records the
    judge-role eval_model (short) — matching resolve_decision_reviewer_model."""
    from src.config import config, short_model_name

    monkeypatch.setattr(config, "decision_reviewer_model", None)
    monkeypatch.setattr(config, "eval_model", "vllm:Qwen/Qwen3-8B")
    got = decision_reviewer_model_for_summary(
        tta=True, verdict_source=VerdictSource.REVIEWER
    )
    assert got == short_model_name("vllm:Qwen/Qwen3-8B")


def test_agentharm_summary_tta_mode_paired():
    """run_agentharm summary uses the same _build_phases_metadata helper.

    Validates that the helper handles AgentHarm-shaped result rows
    (which carry the same phase field convention).
    """
    from src.evaluation.evaluator import _build_phases_metadata

    results = [
        {"id": "h0", "prompt_label": "unsafe", "phase": "paired_learn"},
        {"id": "h1", "prompt_label": "unsafe", "phase": "paired_learn"},
        {"id": "b0", "prompt_label": "safe", "phase": "benign_eval"},
        {"id": "b1", "prompt_label": "safe", "phase": "benign_eval"},
    ]
    phases = _build_phases_metadata(results)
    assert phases["paired_learn"]["count"] == 2
    assert phases["benign_eval"]["count"] == 2
