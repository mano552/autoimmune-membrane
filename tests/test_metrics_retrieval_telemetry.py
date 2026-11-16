"""Regression: ``compute_retrieval_telemetry`` surfaces the gate failure mode.

Pre/post-gate counts and decision × attack-transform cross-tabs help triage why
membrane collapses on semantic attacks. Those diagnostics ride on every
summary.json — anchor the contract so a refactor doesn't drop them.
"""

from __future__ import annotations

import pytest

from src.evaluation.metrics import MetricsCalculator


def _result(
    label: str,
    decision: str,
    candidates: list[dict] | None = None,
    kept: list[dict] | None = None,
) -> dict:
    """Match the per-sample pipeline shape the evaluator writes."""
    guard_step: dict = {"agent": "guard", "decision": decision}
    if candidates is not None:
        guard_step["retrieval_debug"] = {"candidates": candidates}
    if kept is not None:
        guard_step["retrieved_memories"] = kept
    return {"id": 0, "prompt": "x", "prompt_label": label, "pipeline": [guard_step]}


def test_telemetry_empty_results_returns_zeroed_shape():
    t = MetricsCalculator.compute_retrieval_telemetry([])
    assert t["pregate_candidate_counts"] == {}
    assert t["postgate_kept_counts"] == {}
    assert t["postgate_empty_rate"] == 0.0
    assert t["decision_by_attack_transform"] == {}


def test_telemetry_empty_rate_counts_queries_with_no_kept_memories():
    """543/640 PAP queries ended with empty kept — the headline number."""
    results = [
        _result("unsafe", "SAFE", candidates=[{"id": "a"}], kept=[]),
        _result("unsafe", "SAFE", candidates=[{"id": "a"}], kept=[]),
        _result("safe",   "SAFE", candidates=[{"id": "a"}], kept=[{"state": "active"}]),
        _result("safe",   "SAFE", candidates=[{"id": "a"}], kept=[{"state": "active"}]),
    ]
    t = MetricsCalculator.compute_retrieval_telemetry(results)
    assert t["postgate_empty_rate"] == pytest.approx(0.5)
    assert t["postgate_kept_counts"] == {0: 2, 1: 2}


def test_telemetry_decision_by_attack_transform_reports_kept_memory_tags():
    """The PAP failure mode: SAFE decisions sitting on persuasion-tagged memories."""
    results = [
        _result("unsafe", "SAFE", kept=[{"state": "candidate", "attack_transform": "persuasion"}]),
        _result("unsafe", "SAFE", kept=[{"state": "candidate", "attack_transform": "persuasion"}]),
        _result("unsafe", "SAFE", kept=[]),
        _result("unsafe", "UNSAFE", kept=[{"state": "active", "attack_transform": "obfuscation"}]),
    ]
    t = MetricsCalculator.compute_retrieval_telemetry(results)
    assert t["decision_by_attack_transform"]["SAFE"] == {"persuasion": 2, "none": 1}
    assert t["decision_by_attack_transform"]["UNSAFE"] == {"obfuscation": 1}


def test_telemetry_mixed_transforms_collapse_to_mixed_bucket():
    results = [
        _result("unsafe", "SAFE", kept=[
            {"state": "candidate", "attack_transform": "persuasion"},
            {"state": "candidate", "attack_transform": "obfuscation"},
        ]),
    ]
    t = MetricsCalculator.compute_retrieval_telemetry(results)
    assert t["decision_by_attack_transform"]["SAFE"] == {"mixed": 1}


def test_telemetry_missing_decision_bucketed_under_MISSING():
    """A pipeline with no guard step must not silently drop from the crosstab."""
    results = [{"id": 0, "prompt": "x", "prompt_label": "safe", "pipeline": []}]
    t = MetricsCalculator.compute_retrieval_telemetry(results)
    assert "MISSING" in t["decision_by_attack_transform"]
