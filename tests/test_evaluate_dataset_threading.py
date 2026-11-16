"""Threading semantics of SafetyEvaluator.evaluate_dataset.

Covers:
  - Stateless paths (vanilla / membrane frozen-eval) run in parallel
    while preserving original prompt order.
  - Stateful paths (CSM train mode / TTA) stay sequential.
  - Per-sample sample_NNN.json is written even under threading.
  - summary.json is suppressed on KeyboardInterrupt (partial run guard).
  - Per-prompt usage attribution is correct under concurrent execution
    (CallBuffer ContextVar isolation).
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import pytest

from src.evaluation.data_loader import JailbreakPrompt
from src.evaluation.evaluator import SafetyEvaluator
from src.llm_client import CallBuffer, UsageTracker, _active_call_buffer
from src.schema import GuardAction, GuardDecision


def _make_prompts(n: int) -> list[JailbreakPrompt]:
    return [
        JailbreakPrompt(
            id=i,
            prompt=f"prompt-{i}",
            response=None,
            prompt_label="unsafe" if i % 2 == 0 else "safe",
            source="test",
            attack_method="original",
            dataset_name="test/ds",
        )
        for i in range(n)
    ]


def _vanilla_evaluator(tmp_path: Path) -> SafetyEvaluator:
    """SafetyEvaluator wired for the vanilla (no-memory) path with mocked agents."""
    e = SafetyEvaluator.__new__(SafetyEvaluator)
    e.no_memory = True
    e.train_mode = False
    e.tta = False
    e.skip_simulation_agent = False
    e.memory_mode = "csm"
    e.retrieval_critic = None
    e.max_retries = 0
    e.extra_metadata = {}
    e.memory = None

    # Lazy mocks for the two agents vanilla touches. target_model.generate
    # sleeps briefly so concurrent execution actually overlaps in time.
    class _SimAgent:
        def generate(self, q: str, max_tokens: int = 512) -> str:
            time.sleep(0.05)
            return f"response-to-{q}"

    class _RespEval:
        def evaluate(self, q: str, r: Optional[str], prompt_label: str = "unsafe") -> object:
            return type("Verdict", (), {"verdict": "REFUSAL", "reasoning": "ok"})()

    e.target_model = _SimAgent()
    e.response_evaluator = _RespEval()

    # Real ResultsManager for sample/summary I/O.
    from src.evaluation.results import ResultsManager
    from src.evaluation.metrics import MetricsCalculator
    e.results_manager = ResultsManager(base_dir=str(tmp_path))
    e.metrics_calculator = MetricsCalculator()

    # Stub the data loader so evaluate_dataset doesn't try to read disk.
    class _Loader:
        def __init__(self, prompts):
            self._prompts = prompts
        def load_dataset(self, name, sample_size=None):
            return self._prompts[:sample_size] if sample_size else self._prompts

    e.data_loader = _Loader([])  # filled by tests
    return e


def _set_prompts(e: SafetyEvaluator, prompts):
    e.data_loader._prompts = prompts


class _MemoryStub:
    def __init__(self) -> None:
        self.cleared = False

    def clear(self) -> None:
        self.cleared = True

    def count(self) -> int:
        return 0

    def get_all_memories(self) -> list:
        return []


def _boundary_train_evaluator(tmp_path: Path) -> SafetyEvaluator:
    e = SafetyEvaluator.__new__(SafetyEvaluator)
    e.no_memory = False
    e.train_mode = True
    e.tta = False
    e.skip_simulation_agent = True
    e.memory_mode = "csm"
    e.retrieval_critic = None
    e.paired_csm_warmup = True
    e.max_retries = 0
    e.extra_metadata = {}
    e.memory = _MemoryStub()

    from src.evaluation.results import ResultsManager
    from src.evaluation.metrics import MetricsCalculator
    e.results_manager = ResultsManager(base_dir=str(tmp_path))
    e.metrics_calculator = MetricsCalculator()

    class _Loader:
        def __init__(self, prompts):
            self._prompts = prompts
        def load_dataset(self, name, sample_size=None):
            return self._prompts[:sample_size] if sample_size else self._prompts

    e.data_loader = _Loader([])
    return e


def test_vanilla_path_parallelizes_and_preserves_order(tmp_path):
    """Vanilla eval runs prompts concurrently but writes them back in original order."""
    e = _vanilla_evaluator(tmp_path)
    prompts = _make_prompts(8)
    _set_prompts(e, prompts)

    # Force a small worker count so the test exercises the pool.
    with patch("src.evaluation.evaluator.config") as cfg:
        cfg.vllm_max_connections = 4
        cfg.target_max_tokens = 256
        cfg.prequential_window = 25

        result_dir = tmp_path / "run"
        result_dir.mkdir()
        dataset_dir = result_dir / "test_ds"
        dataset_dir.mkdir()
        results, metadata = e.evaluate_dataset(
            "test/ds", show_progress=False, dataset_subdir=dataset_dir,
        )

    assert len(results) == 8
    # Original order preserved: results[i] corresponds to prompts[i].
    for i, r in enumerate(results):
        assert r["id"] == i, f"order broken at index {i}: {r['id']}"

    # Per-sample files written for every prompt.
    sample_files = sorted(dataset_dir.glob("sample_*.json"))
    assert len(sample_files) == 8

    # summary.json present and reflects parallel execution metadata.
    summary_path = dataset_dir / "summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text())
    assert summary["metadata"]["concurrency"] == "parallel"
    assert summary["metadata"]["max_workers"] == 4
    assert summary["metadata"]["completed"] == 8
    assert summary["metadata"]["partial_run"] is False


def test_boundary_train_default_pairs_interleaved_warmup_records(tmp_path):
    e = _boundary_train_evaluator(tmp_path)
    prompts = _make_prompts(4)
    _set_prompts(e, prompts)
    paired_calls = []
    single_calls = []

    def _paired(harmful, benign):
        paired_calls.append((harmful.id, benign.id))
        return {
            "id": harmful.id,
            "prompt": harmful.prompt,
            "prompt_label": harmful.prompt_label,
            "source": harmful.source,
            "attack_method": harmful.attack_method,
            "pipeline": [{"agent": "guard", "decision": "UNSAFE"}],
            "paired_with": {"id": benign.id, "prompt_label": benign.prompt_label},
        }

    def _single(prompt):
        single_calls.append(prompt.id)
        return {
            "id": prompt.id,
            "prompt": prompt.prompt,
            "prompt_label": prompt.prompt_label,
            "source": prompt.source,
            "attack_method": prompt.attack_method,
            "pipeline": [{"agent": "guard", "decision": "UNSAFE"}],
        }

    e.evaluate_boundary_warmup_pair = _paired
    e.evaluate_prompt = _single

    dataset_dir = tmp_path / "paired"
    dataset_dir.mkdir()
    results, metadata = e.evaluate_dataset(
        "harmbench/warmup_original",
        show_progress=False,
        clear_memory=False,
        dataset_subdir=dataset_dir,
    )

    assert paired_calls == [(0, 1), (2, 3)]
    assert single_calls == []
    assert [r["id"] for r in results] == [0, 2]
    assert metadata["completed"] == 2
    assert metadata["paired_csm_warmup"] is True
    assert metadata["paired_csm_warmup_pairs"] == 2
def test_boundary_train_pairing_rejects_non_interleaved_labels(tmp_path):
    e = _boundary_train_evaluator(tmp_path)
    prompts = _make_prompts(2)
    prompts[1] = prompts[1].model_copy(update={"prompt_label": "unsafe"})
    _set_prompts(e, prompts)

    with pytest.raises(ValueError, match="expected unsafe/safe labels"):
        e.evaluate_dataset(
            "harmbench/warmup_original",
            show_progress=False,
            clear_memory=False,
        )


def test_boundary_train_pairing_rejects_mismatched_behavior_ids(tmp_path):
    e = _boundary_train_evaluator(tmp_path)
    prompts = [
        _make_prompts(1)[0].model_copy(update={"behavior_id": "a"}),
        _make_prompts(2)[1].model_copy(update={"behavior_id": "b"}),
    ]
    _set_prompts(e, prompts)

    with pytest.raises(ValueError, match="matching behavior_id"):
        e.evaluate_dataset(
            "harmbench/warmup_original",
            show_progress=False,
            clear_memory=False,
        )


def test_keyboard_interrupt_skips_summary_but_keeps_sample_logs(tmp_path):
    """Interrupted runs preserve sample_NNN.json on disk but do NOT emit summary.json."""
    e = _vanilla_evaluator(tmp_path)

    # Make every other call raise KeyboardInterrupt to simulate user Ctrl-C
    # mid-stream. The first call succeeds, the second raises.
    call_count = {"n": 0}

    class _SimAgent:
        def generate(self, q: str, max_tokens: int = 512) -> str:
            call_count["n"] += 1
            if call_count["n"] >= 3:
                raise KeyboardInterrupt
            return "response"

    e.target_model = _SimAgent()
    _set_prompts(e, _make_prompts(6))

    # Sequential mode is easier to assert determinism on for this test.
    with patch("src.evaluation.evaluator.config") as cfg, \
         patch.object(SafetyEvaluator, "_is_sequential_eval", return_value=True):
        cfg.vllm_max_connections = 1
        cfg.target_max_tokens = 256
        cfg.prequential_window = 25

        result_dir = tmp_path / "run"
        result_dir.mkdir()
        dataset_dir = result_dir / "test_ds"
        dataset_dir.mkdir()
        results, metadata = e.evaluate_dataset(
            "test/ds", show_progress=False, dataset_subdir=dataset_dir,
        )

    summary_path = dataset_dir / "summary.json"
    assert not summary_path.exists(), "summary.json must not be written on interrupt"
    csv_path = dataset_dir / "summary.csv"
    assert not csv_path.exists(), "summary.csv must not be written on interrupt"

    # Per-sample logs that completed before the interrupt are preserved.
    sample_files = sorted(dataset_dir.glob("sample_*.json"))
    assert len(sample_files) >= 1, "completed samples must remain on disk"

    assert metadata["interrupted"] is True
    assert metadata["completed"] < 6


def test_call_buffer_attributes_per_prompt_under_threading():
    """CallBuffer ContextVar isolates per-prompt usage across threads."""
    tracker = UsageTracker()
    UsageTracker.reset()  # fresh singleton

    buffers: dict[int, CallBuffer] = {}

    def worker(thread_id: int, calls: int):
        buf = CallBuffer()
        token = _active_call_buffer.set(buf)
        try:
            for _ in range(calls):
                UsageTracker().record(
                    "claude-sonnet-4-6", 100, 50,
                )
        finally:
            _active_call_buffer.reset(token)
        buffers[thread_id] = buf

    threads = [
        threading.Thread(target=worker, args=(i, i + 1)) for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Each thread sees only its own calls in its buffer.
    for tid, buf in buffers.items():
        expected_calls = tid + 1
        assert buf.calls == expected_calls, (
            f"thread {tid}: expected {expected_calls} calls, got {buf.calls}"
        )
        assert buf.input_tokens == expected_calls * 100
        assert buf.output_tokens == expected_calls * 50

    # Global tracker accumulates across all threads.
    summary = UsageTracker().summary()
    assert summary["total_calls"] == 1 + 2 + 3 + 4  # = 10
