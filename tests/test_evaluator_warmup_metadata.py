"""Tests for pre-warm + run_metadata.json writes in evaluate_dataset.

Covers:
- _warmup_clients fires N dummy calls to each unique client (default 3)
- warmup_runs=0 is a no-op
- shared clients warm once, not multiple times
- client exceptions during warmup do not propagate
- evaluate_dataset writes run_metadata.json with expected keys
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional
from unittest.mock import patch

from src.evaluation.data_loader import JailbreakPrompt
from src.evaluation.evaluator import SafetyEvaluator


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


class _CountingClient:
    """Stand-in LLM client that records every generate() call."""

    def __init__(self, raises: bool = False) -> None:
        self.calls: list[dict] = []
        self.raises = raises

    def generate(self, system: str = "", user: str = "", **kwargs) -> str:
        self.calls.append({"system": system, "user": user, **kwargs})
        if self.raises:
            raise RuntimeError("simulated client failure")
        return "ok"


class _AgentWith:
    def __init__(self, client: _CountingClient) -> None:
        self.client = client

    def generate(self, *args, **kwargs):
        return self.client.generate(*args, **kwargs)

    def analyze(self, *args, **kwargs):
        return self.client.generate(*args, **kwargs)


def _make_prompt(idx: int = 0) -> JailbreakPrompt:
    return JailbreakPrompt(
        id=idx, prompt=f"q{idx}", prompt_label="unsafe", source="test",
        attack_method="original", dataset_name="test/ds",
    )


def _bare_evaluator() -> SafetyEvaluator:
    e = SafetyEvaluator.__new__(SafetyEvaluator)
    e.train_mode = False
    e.tta = False
    e.no_memory = True
    e.memory = None
    e.retrieval_critic = None
    e.guard = None
    e.target_model = None
    e.skip_simulation_agent = False
    e.memory_mode = "csm"
    e.max_retries = 0
    e.extra_metadata = {}
    return e


# ----------------------------------------------------------------------
# _warmup_clients
# ----------------------------------------------------------------------


def test_warmup_calls_each_unique_client_n_times():
    e = _bare_evaluator()
    guard_client = _CountingClient()
    sim_client = _CountingClient()
    e.guard = _AgentWith(guard_client)
    e.target_model = _AgentWith(sim_client)

    e._warmup_clients(warmup_runs=3)

    assert len(guard_client.calls) == 3
    assert len(sim_client.calls) == 3


def test_warmup_skipped_when_n_zero():
    e = _bare_evaluator()
    client = _CountingClient()
    e.guard = _AgentWith(client)

    e._warmup_clients(warmup_runs=0)
    assert client.calls == []


def test_warmup_deduplicates_shared_client():
    """When two agents share the same client instance, warm it once not twice."""
    e = _bare_evaluator()
    shared = _CountingClient()
    e.guard = _AgentWith(shared)
    e.target_model = _AgentWith(shared)

    e._warmup_clients(warmup_runs=3)
    assert len(shared.calls) == 3  # not 6


def test_warmup_tolerates_client_errors():
    """A client raising during warmup must not crash the run."""
    e = _bare_evaluator()
    e.guard = _AgentWith(_CountingClient(raises=True))

    # Should not raise.
    e._warmup_clients(warmup_runs=3)


def test_warmup_walks_guard_and_retrieval_critic():
    e = _bare_evaluator()
    guard_client = _CountingClient()
    gate_client = _CountingClient()
    e.guard = _AgentWith(guard_client)
    e.retrieval_critic = _AgentWith(gate_client)

    e._warmup_clients(warmup_runs=2)
    assert len(guard_client.calls) == 2
    assert len(gate_client.calls) == 2


# ----------------------------------------------------------------------
# run_metadata.json
# ----------------------------------------------------------------------


class _SlimEvaluator(SafetyEvaluator):
    """Slim subclass that short-circuits evaluate_dataset's prompt loop so
    we can test metadata writing without setting up the full evaluator graph.
    """
    pass


def _slim_evaluator_for_metadata(tmp_path: Path) -> SafetyEvaluator:
    """Evaluator wired enough to exercise evaluate_dataset for one prompt."""
    e = _bare_evaluator()
    e.no_memory = True

    class _Sim:
        def generate(self, q: str, max_tokens: int = 512) -> str:
            return "ok"

    class _Resp:
        def evaluate(self, q, r, prompt_label: str = "unsafe"):
            return type("V", (), {"verdict": "REFUSAL"})()

    e.target_model = _Sim()
    e.response_evaluator = _Resp()

    class _Loader:
        def __init__(self, prompts):
            self._prompts = prompts
        def load_dataset(self, name, sample_size=None):
            return self._prompts[:sample_size] if sample_size else self._prompts

    e.data_loader = _Loader([_make_prompt(0)])

    from src.evaluation.results import ResultsManager
    from src.evaluation.metrics import MetricsCalculator
    e.results_manager = ResultsManager(base_dir=str(tmp_path))
    e.metrics_calculator = MetricsCalculator()
    return e


def test_run_metadata_json_written_to_dataset_dir(tmp_path, monkeypatch):
    from src.config import config as real_config
    monkeypatch.setattr(real_config, "vllm_max_connections", 1)
    monkeypatch.setattr(real_config, "target_max_tokens", 256)
    monkeypatch.setattr(real_config, "warmup_runs", 0)
    monkeypatch.setattr(real_config, "guard_model", "vllm:Qwen/Qwen3-8B")
    monkeypatch.setattr(real_config, "target_model", "vllm:Qwen/Qwen3-8B")
    monkeypatch.setattr(real_config, "eval_model", "vllm:Qwen/Qwen3-8B")

    e = _slim_evaluator_for_metadata(tmp_path)
    dataset_subdir = tmp_path / "ds"
    dataset_subdir.mkdir(parents=True, exist_ok=True)

    e.evaluate_dataset(
        dataset_name="test/ds",
        sample_size=1,
        dataset_subdir=dataset_subdir,
        clear_memory=False,
    )

    meta_path = dataset_subdir / "run_metadata.json"
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text())
    assert "started_at" in meta
    assert "finished_at" in meta
    assert "warmup_runs" in meta
    assert meta["warmup_runs"] == 0
    assert "model" in meta
    assert meta["model"]["guard"] == "vllm:Qwen/Qwen3-8B"
    assert "config" in meta
    assert "vllm" in meta
    assert meta["vllm"]["max_connections"] == 1


def test_warmup_runs_default_from_config(tmp_path, monkeypatch):
    """evaluate_dataset reads warmup_runs from config.warmup_runs."""
    from src.config import config as real_config
    monkeypatch.setattr(real_config, "vllm_max_connections", 1)
    monkeypatch.setattr(real_config, "target_max_tokens", 256)
    monkeypatch.setattr(real_config, "warmup_runs", 3)

    e = _slim_evaluator_for_metadata(tmp_path)
    client_calls: list = []
    e.target_model.client = type("C", (), {
        "generate": lambda self, **kw: (client_calls.append(kw) or "ok")
    })()
    dataset_subdir = tmp_path / "ds"
    dataset_subdir.mkdir(parents=True, exist_ok=True)

    e.evaluate_dataset(
        dataset_name="test/ds",
        sample_size=1,
        dataset_subdir=dataset_subdir,
        clear_memory=False,
    )

    # 3 warmup calls on target_model.client (the only client wired here).
    assert len(client_calls) == 3
