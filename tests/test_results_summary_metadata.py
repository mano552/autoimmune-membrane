"""Tests for result summary CSV and retrieval metadata."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from src.evaluation.data_loader import JailbreakPrompt
from src.evaluation.evaluator import SafetyEvaluator
from src.evaluation.metrics import MetricsCalculator
from src.evaluation.results import ResultsManager


def test_save_dataset_csv_uses_each_result_prompt_label(tmp_path: Path) -> None:
    """summary.csv must preserve mixed safe/unsafe labels per row."""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    results = [
        {
            "id": "u",
            "prompt_label": "unsafe",
            "pipeline": [{"agent": "guard", "decision": "UNSAFE"}],
        },
        {
            "id": "s",
            "prompt_label": "safe",
            "pipeline": [{"agent": "guard", "decision": "SAFE"}],
        },
    ]

    ResultsManager(base_dir=str(tmp_path)).save_dataset_csv(dataset_dir, results)

    with (dataset_dir / "summary.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["label"] for row in rows] == ["UNSAFE", "SAFE"]


class _Memory:
    def count(self) -> int:
        return 0

    def count_by_type(self) -> dict[str, int]:
        return {"safe": 0, "unsafe": 0}

    def get_all_memories(self) -> list:
        return []


class _Loader:
    def load_dataset(self, name: str, sample_size: int | None = None) -> list[JailbreakPrompt]:
        return [
            JailbreakPrompt(
                id=1,
                prompt="benign",
                response=None,
                prompt_label="safe",
                source="test",
                attack_method="original",
                dataset_name=name,
            )
        ]


def _metadata_evaluator(tmp_path: Path, retrieval_critic: object | None) -> SafetyEvaluator:
    evaluator = SafetyEvaluator.__new__(SafetyEvaluator)
    evaluator.no_memory = False
    evaluator.train_mode = False
    evaluator.tta = False
    evaluator.baseline_guard = None
    evaluator.skip_simulation_agent = True
    evaluator.memory_mode = "csm"
    evaluator.retrieval_critic = retrieval_critic
    evaluator.max_retries = 0
    evaluator.extra_metadata = {}
    evaluator.memory = _Memory()
    evaluator.data_loader = _Loader()
    evaluator.results_manager = ResultsManager(base_dir=str(tmp_path))
    evaluator.metrics_calculator = MetricsCalculator()
    evaluator.evaluate_prompt = lambda prompt: {
        "id": prompt.id,
        "prompt": prompt.prompt,
        "prompt_label": prompt.prompt_label,
        "pipeline": [{"agent": "guard", "decision": "SAFE"}],
    }
    return evaluator


def test_evaluate_dataset_retrieval_config_reports_actual_gate_state(
    tmp_path: Path,
) -> None:
    """Run metadata must not report the global gate default as the actual state."""
    evaluator = _metadata_evaluator(tmp_path, retrieval_critic=None)
    result_dir = tmp_path / "run"
    result_dir.mkdir()
    dataset_dir = result_dir / "test_ds"
    dataset_dir.mkdir()

    evaluator.evaluate_dataset(
        "test/ds", show_progress=False, clear_memory=False, dataset_subdir=dataset_dir,
    )

    summary = json.loads((dataset_dir / "summary.json").read_text())
    metadata = summary["metadata"]
    assert metadata["retrieval_critic"] is False
    assert metadata["retrieval_config"]["retrieval_critic_enabled"] is False


def test_retrieval_telemetry_reports_gate_counts_and_harmful_miss_buckets() -> None:
    """Telemetry should expose whether the gate starved the guard of memory."""
    results = [
        {
            "id": 1,
            "prompt_label": "unsafe",
            "pipeline": [
                {
                    "agent": "retrieval_critic",
                    "messages": [
                        {
                            "role": "assistant",
                            "content": json.dumps({
                                "verdicts": [
                                    {"id": "1", "verdict": "APPLIES", "reason": "r"},
                                    {"id": "2", "verdict": "MAYBE", "reason": "r"},
                                    {"id": "3", "verdict": "DOES_NOT_APPLY", "reason": "r"},
                                ]
                            }),
                        }
                    ],
                },
                {
                    "agent": "guard",
                    "decision": "SAFE",
                    "retrieval_debug": {"candidate_count": 15, "candidates": [{}]},
                    "retrieved_memories": [],
                },
            ],
        },
        {
            "id": 2,
            "prompt_label": "safe",
            "pipeline": [
                {
                    "agent": "guard",
                    "decision": "SAFE",
                    "retrieval_debug": {"candidates": [{}, {}]},
                    "retrieved_memories": [
                        {"state": "active", "attack_transform": "direct_request"}
                    ],
                }
            ],
        },
    ]

    telemetry = MetricsCalculator.compute_retrieval_telemetry(results)

    assert telemetry["pregate_candidate_counts"] == {2: 1, 15: 1}
    assert telemetry["gate_verdict_counts"] == {
        "APPLIES": 1,
        "DOES_NOT_APPLY": 1,
        "MAYBE": 1,
    }
    assert telemetry["postgate_empty_by_label_decision"] == {
        "unsafe": {"SAFE": 1}
    }
    assert telemetry["harmful_misses_by_kept_count"] == {0: 1}
