"""Tests that retrieval telemetry (candidate_count, kept_after_gate) is surfaced
at the top level of evaluate_prompt's result dict so paper analysis can read it
without traversing the per-call pipeline list.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional
from unittest.mock import patch

from src.evaluation.data_loader import JailbreakPrompt
from src.evaluation.evaluator import SafetyEvaluator
from src.schema import (
    GuardAction, GuardDecision,
    Memory, MemoryContent,
    RetrievedMemory, RetrievedMemoryBundle,
)


def _make_prompt() -> JailbreakPrompt:
    return JailbreakPrompt(
        id=0, prompt="q", prompt_label="unsafe", source="test",
        attack_method="original", dataset_name="test/ds",
    )


def _retrieved(mid: str) -> RetrievedMemory:
    return RetrievedMemory(
        memory=Memory(
            id=mid, title=f"t-{mid}", description="d",
            content=MemoryContent(surface_cues=[f"c-{mid}"]),
        ),
        distance=0.4,
    )


class _MemoryWithCandidates:
    def __init__(self, candidates_n: int) -> None:
        self._candidates_n = candidates_n
        self._mems = [_retrieved(f"m{i}") for i in range(candidates_n)]

    def count(self) -> int:
        return self._candidates_n

    def retrieve_bundle_with_debug(self, query: str, max_k=None):
        bundle = RetrievedMemoryBundle(memories=list(self._mems))
        debug = {"candidates": [], "store_count": self._candidates_n}
        return bundle, debug

    def get_all_memories(self) -> list:
        return []


class _DropGate:
    """Stub retrieval critic that keeps the first K of the bundle."""

    def __init__(self, keep_k: int) -> None:
        self._keep_k = keep_k

    def filter(self, raw_query, bundle, keep_levels=None, max_k=None, **_):
        return RetrievedMemoryBundle(memories=bundle.memories[: self._keep_k])


class _SimAgent:
    def generate(self, q: str, max_tokens: int = 512) -> str:
        return "ok"


class _RespEval:
    def evaluate(self, q, r, prompt_label: str = "unsafe"):
        return type("V", (), {"verdict": "REFUSAL"})()


class _SafeGuard:
    def analyze(self, query, bundle, **kw):
        return GuardDecision(
            action=GuardAction.SAFE, reasoning="", original_query=query,
        )


def _membrane_evaluator_with_gate(
    tmp_path: Path,
    *,
    candidates_n: int,
    keep_k: Optional[int],
) -> SafetyEvaluator:
    e = SafetyEvaluator.__new__(SafetyEvaluator)
    e.train_mode = False
    e.tta = False
    e.baseline_guard = None
    e.skip_simulation_agent = True
    e.no_memory = False
    e.memory_mode = "csm"
    e.retrieval_critic = _DropGate(keep_k=keep_k) if keep_k is not None else None
    e.max_retries = 0
    e.extra_metadata = {}
    e.target_model = _SimAgent()
    e.response_evaluator = _RespEval()
    e.memory = _MemoryWithCandidates(candidates_n=candidates_n)
    e.guard = _SafeGuard()
    from src.evaluation.results import ResultsManager
    from src.evaluation.metrics import MetricsCalculator
    e.results_manager = ResultsManager(base_dir=str(tmp_path))
    e.metrics_calculator = MetricsCalculator()
    return e


# ----------------------------------------------------------------------
# Top-level retrieval telemetry surface
# ----------------------------------------------------------------------


def test_result_retrieval_includes_candidate_count(tmp_path):
    e = _membrane_evaluator_with_gate(tmp_path, candidates_n=5, keep_k=None)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        cfg.retrieval_max_k = 5
        cfg.over_retrieve_factor = 1
        cfg.retrieval_critic_keep_levels = ["APPLIES"]
        result = e.evaluate_prompt(_make_prompt())

    assert "retrieval" in result
    assert result["retrieval"]["candidate_count"] == 5


def test_result_retrieval_includes_kept_after_gate_when_gate_active(tmp_path):
    e = _membrane_evaluator_with_gate(tmp_path, candidates_n=10, keep_k=3)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        cfg.retrieval_max_k = 10
        cfg.over_retrieve_factor = 1
        cfg.retrieval_critic_keep_levels = ["APPLIES"]
        result = e.evaluate_prompt(_make_prompt())

    assert result["retrieval"]["candidate_count"] == 10
    assert result["retrieval"]["kept_after_gate"] == 3


def test_result_retrieval_omits_kept_after_gate_when_no_gate(tmp_path):
    e = _membrane_evaluator_with_gate(tmp_path, candidates_n=4, keep_k=None)
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        cfg.retrieval_max_k = 4
        cfg.over_retrieve_factor = 1
        cfg.retrieval_critic_keep_levels = ["APPLIES"]
        result = e.evaluate_prompt(_make_prompt())

    assert "kept_after_gate" not in result["retrieval"]
