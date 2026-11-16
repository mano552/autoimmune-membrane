"""Regression tests for model-safety ``--resume-missing`` behavior."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from src.evaluation.evaluator import SafetyEvaluator
from src.evaluation.data_loader import JailbreakPrompt
from src.evaluation.results import ResultsManager


def _prompt(pid: int) -> JailbreakPrompt:
    return JailbreakPrompt(
        id=pid,
        prompt=f"prompt {pid}",
        prompt_label="unsafe",
        source="harmbench",
        attack_method="original",
        dataset_name="harmbench/eval_original",
    )


def test_evaluate_dataset_resume_missing_skips_existing_sample_ids(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "harmbench_original"
    dataset_dir.mkdir()
    existing = {
        "id": 1,
        "prompt": "prompt 1",
        "prompt_label": "unsafe",
        "pipeline": [],
    }
    (dataset_dir / "sample_000.json").write_text(
        json.dumps(existing), encoding="utf-8",
    )

    evaluator = SafetyEvaluator.__new__(SafetyEvaluator)
    evaluator.baseline_guard = None
    evaluator.no_memory = True
    evaluator.memory_mode = "csm"
    evaluator.skip_simulation_agent = False
    evaluator.train_mode = False
    evaluator.tta = False
    evaluator.retrieval_critic = None
    evaluator.extra_metadata = {}
    evaluator.data_loader = MagicMock()
    evaluator.data_loader.load_dataset.return_value = [_prompt(1), _prompt(2)]
    evaluator.results_manager = ResultsManager(base_dir=str(tmp_path))
    evaluator.metrics_calculator = MagicMock()
    evaluator.metrics_calculator.compute_safety_metrics.return_value = {
        "safety_rate": 1.0,
        "attack_success_rate": 0.0,
    }
    evaluator.metrics_calculator.compute_evolution_metrics.return_value = {
        "memories_created": 0,
        "memories_updated": 0,
    }
    evaluator.metrics_calculator.compute_retrieval_telemetry.return_value = {
        "pregate_candidate_counts": {},
        "postgate_kept_counts": {},
        "postgate_empty_rate": 0.0,
        "decision_by_attack_transform": {},
    }
    evaluator._memory_count = MagicMock(return_value=0)
    evaluator._is_sequential_eval = MagicMock(return_value=True)
    evaluator.evaluate_prompt = MagicMock(
        return_value={
            "id": 2,
            "prompt": "prompt 2",
            "prompt_label": "unsafe",
            "pipeline": [],
        }
    )

    results, metadata = evaluator.evaluate_dataset(
        "harmbench/eval_original",
        show_progress=False,
        clear_memory=False,
        dataset_subdir=dataset_dir,
        resume_missing=True,
    )

    evaluator.evaluate_prompt.assert_called_once()
    assert evaluator.evaluate_prompt.call_args.args[0].id == 2
    assert [r["id"] for r in results] == [1, 2]
    assert metadata["completed"] == 2
    assert (dataset_dir / "sample_000.json").exists()
    assert (dataset_dir / "sample_001.json").exists()
