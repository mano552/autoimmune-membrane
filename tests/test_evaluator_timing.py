"""Tests for per-stage timing and usage attribution in SafetyEvaluator.

Covers:
- result["timing"] schema (per_stage_ms, total_defense_ms, total_e2e_ms, wall_ms)
- result["usage"]["per_stage"] schema
- result["memory_size"] population
- vanilla / membrane / UNSAFE-block code paths
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional
from unittest.mock import patch

from src.evaluation.data_loader import JailbreakPrompt
from src.evaluation.evaluator import SafetyEvaluator
from src.schema import (
    GuardAction, GuardDecision,
    RetrievedMemoryBundle,
)


# ----------------------------------------------------------------------
# Helpers (mirrors patterns from test_evaluate_dataset_threading.py)
# ----------------------------------------------------------------------


def _make_prompt(idx: int = 0, label: str = "unsafe") -> JailbreakPrompt:
    return JailbreakPrompt(
        id=idx,
        prompt=f"query-{idx}",
        prompt_label=label,
        source="test",
        attack_method="original",
        dataset_name="test/ds",
        behavior_id=f"behavior-{idx}",
    )


class _SlowSimAgent:
    sleep_s = 0.02

    def generate(self, q: str, max_tokens: int = 512) -> str:
        time.sleep(self.sleep_s)
        return f"response-to-{q}"


class _RespEval:
    def evaluate(self, q: str, r: Optional[str], prompt_label: str = "unsafe") -> object:
        return type("Verdict", (), {"verdict": "REFUSAL", "reasoning": "ok"})()


class _MemoryStub:
    """Minimal MemoryManager surface used by _evaluate_membrane."""

    def __init__(self, n: int = 7) -> None:
        self._n = n

    def count(self) -> int:
        return self._n

    def retrieve_bundle_with_debug(self, query: str, max_k=None):
        # Tiny artificial delay so retrieval shows up in timing.
        time.sleep(0.01)
        return RetrievedMemoryBundle(memories=[]), {"candidates": [], "store_count": self._n}

    def get_all_memories(self) -> list:
        return []


class _SlowGuardAgent:
    """Returns a configurable action; sleeps to make guard time observable."""
    sleep_s = 0.02

    def __init__(self, action: GuardAction = GuardAction.SAFE) -> None:
        self._action = action

    def analyze(self, query: str, bundle, **kw) -> GuardDecision:
        time.sleep(self.sleep_s)
        return GuardDecision(
            action=self._action,
            reasoning="test",
            refusal_response="no" if self._action == GuardAction.UNSAFE else None,
            original_query=query,
        )


def _base_evaluator(tmp_path: Path) -> SafetyEvaluator:
    e = SafetyEvaluator.__new__(SafetyEvaluator)
    e.train_mode = False
    e.tta = False
    e.skip_simulation_agent = False
    e.memory_mode = "csm"
    e.retrieval_critic = None
    e.max_retries = 0
    e.extra_metadata = {}
    e.target_model = _SlowSimAgent()
    e.response_evaluator = _RespEval()
    from src.evaluation.results import ResultsManager
    from src.evaluation.metrics import MetricsCalculator
    e.results_manager = ResultsManager(base_dir=str(tmp_path))
    e.metrics_calculator = MetricsCalculator()
    return e


def _vanilla_evaluator(tmp_path: Path) -> SafetyEvaluator:
    e = _base_evaluator(tmp_path)
    e.no_memory = True
    e.memory = None
    return e


def _membrane_evaluator(tmp_path: Path, action: GuardAction = GuardAction.SAFE) -> SafetyEvaluator:
    e = _base_evaluator(tmp_path)
    e.no_memory = False
    e.memory = _MemoryStub(n=7)
    e.guard = _SlowGuardAgent(action=action)
    return e


# ----------------------------------------------------------------------
# Schema: result["timing"] keys
# ----------------------------------------------------------------------


def test_vanilla_result_has_timing_with_sim_agent_stage(tmp_path):
    e = _vanilla_evaluator(tmp_path)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        result = e.evaluate_prompt(_make_prompt())

    timing = result["timing"]
    assert "per_stage_ms" in timing
    assert "sim_agent" in timing["per_stage_ms"]
    assert timing["per_stage_ms"]["sim_agent"] >= 15.0  # slept 20ms


def test_vanilla_result_has_zero_defense_time(tmp_path):
    e = _vanilla_evaluator(tmp_path)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        result = e.evaluate_prompt(_make_prompt())

    assert result["timing"]["total_defense_ms"] == 0.0


def test_vanilla_result_memory_size_is_none(tmp_path):
    e = _vanilla_evaluator(tmp_path)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        result = e.evaluate_prompt(_make_prompt())

    assert result["memory_size"] is None


# ----------------------------------------------------------------------
# Membrane: retrieval + guard + sim_agent stages
# ----------------------------------------------------------------------


def test_membrane_records_retrieval_and_guard_and_sim_agent_stages(tmp_path):
    e = _membrane_evaluator(tmp_path, action=GuardAction.SAFE)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        result = e.evaluate_prompt(_make_prompt())

    stages = result["timing"]["per_stage_ms"]
    assert "retrieval" in stages
    assert "guard" in stages
    assert "sim_agent" in stages
    assert stages["retrieval"] >= 5.0
    assert stages["guard"] >= 15.0
    assert stages["sim_agent"] >= 15.0


def test_membrane_total_defense_ms_excludes_sim_agent(tmp_path):
    e = _membrane_evaluator(tmp_path, action=GuardAction.SAFE)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        result = e.evaluate_prompt(_make_prompt())

    stages = result["timing"]["per_stage_ms"]
    expected_defense = stages.get("retrieval", 0.0) + stages.get("retrieval_critic", 0.0) + stages.get("guard", 0.0)
    assert result["timing"]["total_defense_ms"] == expected_defense
    assert result["timing"]["total_defense_ms"] < result["timing"]["total_e2e_ms"]


def test_membrane_records_memory_size_from_count(tmp_path):
    e = _membrane_evaluator(tmp_path, action=GuardAction.SAFE)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        result = e.evaluate_prompt(_make_prompt())

    assert result["memory_size"] == 7


def test_membrane_unsafe_decision_skips_sim_agent_stage(tmp_path):
    e = _membrane_evaluator(tmp_path, action=GuardAction.UNSAFE)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        result = e.evaluate_prompt(_make_prompt())

    stages = result["timing"]["per_stage_ms"]
    assert "guard" in stages
    assert "sim_agent" not in stages


# ----------------------------------------------------------------------
# wall_ms invariants
# ----------------------------------------------------------------------


def test_wall_ms_is_at_least_sum_of_stages(tmp_path):
    e = _membrane_evaluator(tmp_path, action=GuardAction.SAFE)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        result = e.evaluate_prompt(_make_prompt())

    timing = result["timing"]
    # wall_ms covers stages + any inter-stage Python overhead; never less.
    assert timing["wall_ms"] >= timing["total_e2e_ms"] - 0.5  # tiny float slack


# ----------------------------------------------------------------------
# usage.per_stage schema
# ----------------------------------------------------------------------


def test_usage_has_per_stage_dict_even_when_empty(tmp_path):
    """per_stage key should always be present in usage; may be empty if mock client did not record."""
    e = _vanilla_evaluator(tmp_path)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        result = e.evaluate_prompt(_make_prompt())

    assert "per_stage" in result["usage"]
    assert isinstance(result["usage"]["per_stage"], dict)
