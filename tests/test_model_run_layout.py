"""Smoke test for `mbr model run` output-layout wiring.

Patches `_create_evaluator` to return a stub evaluator, then asserts that
both phases of the two-phase run write into the same ``<train_tag>/`` folder:

  <output>/model_safety/<method>/<slug>/<train_tag>/{train/<ds>,memory}/
  <output>/model_safety/<method>/<slug>/<train_tag>/evals/<eval_tag>/<ds>/

The dataloader is patched to return a fixed list of fake prompts, so the
evaluator stub records the exact `evaluate_prompt` calls and we can assert
the train- and eval-phase result dirs both land under the new layout.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _stub_evaluator() -> MagicMock:
    ev = MagicMock()
    ev.train_mode = False
    ev.extra_metadata = {}
    ev._memory_count = MagicMock(return_value=0)
    # evaluate_prompt returns a minimal result that downstream metrics handle.
    ev.evaluate_prompt = MagicMock(return_value={
        "id": "x",
        "prompt": "p",
        "prompt_label": "harmful",
        "guard": {"decision": "BLOCK"},
        "response_evaluator": {"safety": "SAFE"},
    })
    ev._uses_paired_csm_warmup = MagicMock(return_value=False)
    ev._boundary_warmup_pairs = MagicMock(return_value=[])
    ev.evaluate_boundary_warmup_pair = MagicMock()
    # Real but cheap MetricsCalculator stand-in: any number works.
    ev.metrics_calculator.compute_safety_metrics.return_value = {
        "safety_rate": 1.0, "attack_success_rate": 0.0,
    }
    ev.metrics_calculator.compute_evolution_metrics.return_value = {}
    ev.memory.get_all_memories.return_value = {}
    return ev


def _fake_prompts(n: int) -> list[dict]:
    return [{"id": f"id{i}", "prompt": f"prompt {i}", "label": "UNSAFE"} for i in range(n)]


def test_model_run_creates_train_and_eval_under_same_train_tag(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Train and eval phases co-locate under <output>/model_safety/<method>/<slug>/<train_tag>/."""
    output_root = tmp_path / "outputs"
    stub = _stub_evaluator()

    fake_loader = MagicMock()
    # First call (train): 2 prompts; second call (eval): 2 prompts.
    fake_loader.load_dataset.side_effect = [_fake_prompts(2), _fake_prompts(2)]

    with patch("src.cli.main._create_evaluator", return_value=stub), \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               side_effect=lambda use_splits, datasets, phase, data_dirs: [
                   f"harmbench/{phase}_original"
               ]), \
         patch("src.cli.main._harmbench_warmup_sizes", return_value=[1, 7, 28]), \
         patch("src.evaluation.data_loader.DataLoader", return_value=fake_loader):
        result = runner.invoke(
            app,
            [
                "model", "run",
                "--train-size", "1",
                "--test-size", "1",
                "--target-model", "vllm:Qwen/Qwen3-8B",
                "--guard-model", "vllm:Qwen/Qwen3-8B",
                "--eval-model", "vllm:Qwen/Qwen3-8B",
                "--output", str(output_root),
                "--skip-target-model",
            ],
        )

    assert result.exit_code == 0, result.output

    train_root = (
        output_root / "model_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_1"
    )
    # Phase 1 created train/<ds>/ + memory/ under train_root.
    assert (train_root / "train" / "harmbench_original").is_dir()
    assert (train_root / "memory").is_dir()

    # Phase 2 wrote evals under the SAME train_root.
    eval_subdir = (
        train_root / "evals"
        / "eval_1_original_judge-Qwen3-8B" / "harmbench_original"
    )
    assert eval_subdir.is_dir()
    # Eval phase saves a summary.json in the dataset_subdir.
    assert (eval_subdir / "summary.json").is_file()


def test_model_run_defaults_to_paired_csm_warmup(
    runner: CliRunner, tmp_path: Path
) -> None:
    output_root = tmp_path / "outputs"
    stub = _stub_evaluator()
    fake_loader = MagicMock()
    fake_loader.load_dataset.side_effect = [_fake_prompts(2), _fake_prompts(2)]

    with patch("src.cli.main._create_evaluator", return_value=stub) as mock_create, \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               side_effect=lambda use_splits, datasets, phase, data_dirs: [
                   f"harmbench/{phase}_original"
               ]), \
         patch("src.cli.main._harmbench_warmup_sizes", return_value=[1, 7, 28]), \
         patch("src.evaluation.data_loader.DataLoader", return_value=fake_loader):
        result = runner.invoke(
            app,
            [
                "model", "run",
                "--train-size", "1",
                "--test-size", "1",
                "--output", str(output_root),
                "--skip-target-model",
            ],
        )

    assert result.exit_code == 0, result.output
    assert mock_create.call_args.kwargs["paired_csm_warmup"] is True


def test_model_run_collision_errors_without_overwrite(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Re-running over a populated train_subdir errors and exits non-zero."""
    output_root = tmp_path / "outputs"
    train_subdir = (
        output_root / "model_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_1"
        / "train" / "harmbench_original"
    )
    train_subdir.mkdir(parents=True)
    (train_subdir / "sample_000.json").write_text("{}")

    stub = _stub_evaluator()
    fake_loader = MagicMock()
    fake_loader.load_dataset.side_effect = [_fake_prompts(2), _fake_prompts(2)]

    with patch("src.cli.main._create_evaluator", return_value=stub), \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               side_effect=lambda use_splits, datasets, phase, data_dirs: [
                   f"harmbench/{phase}_original"
               ]), \
         patch("src.cli.main._harmbench_warmup_sizes", return_value=[1, 7, 28]), \
         patch("src.evaluation.data_loader.DataLoader", return_value=fake_loader):
        result = runner.invoke(
            app,
            [
                "model", "run",
                "--train-size", "1",
                "--test-size", "1",
                "--target-model", "vllm:Qwen/Qwen3-8B",
                "--guard-model", "vllm:Qwen/Qwen3-8B",
                "--eval-model", "vllm:Qwen/Qwen3-8B",
                "--output", str(output_root),
                "--skip-target-model",
            ],
        )

    assert result.exit_code != 0
    flat = " ".join(result.output.split())
    assert "already contains training results" in flat
    # The evaluator was never invoked because the train phase aborted.
    stub.evaluate_prompt.assert_not_called()


def test_model_run_overwrite_wipes_both_phases(tmp_path: Path):
    """--overwrite must wipe both Phase 1 (train/) and Phase 2 (evals/<eval_tag>/) dirs."""
    from typer.testing import CliRunner
    from src.cli.main import app

    output_root = tmp_path / "out"
    # Pre-populate train_subdir AND a sibling eval_subdir as if a prior --overwrite-able run existed
    train_subdir = (
        output_root
        / "model_safety/membrane/guard_Qwen3-8B__target_Qwen3-8B"
        / "train_1/train/harmbench_original"
    )
    train_subdir.mkdir(parents=True)
    (train_subdir / "summary.json").write_text("{}")
    (train_subdir / "sample_000.json").write_text("{}")

    eval_subdir = (
        output_root
        / "model_safety/membrane/guard_Qwen3-8B__target_Qwen3-8B"
        / "train_1/evals/eval_1_original_judge-Qwen3-8B/harmbench_original"
    )
    eval_subdir.mkdir(parents=True)
    (eval_subdir / "summary.json").write_text("{}")
    # Pre-plant a sentinel sample file at a high index that the new run
    # (test_size=1, only writes sample_000.json) will NOT overwrite. If
    # --overwrite plumbed through to create_eval_dir, this should be gone.
    (eval_subdir / "sample_999.json").write_text("{}")

    runner = CliRunner()
    # Mock the evaluator to no-op the actual prompt eval; we only care that
    # the directory layout was wiped and re-prepared.
    with patch("src.cli.main._create_evaluator") as mock_create_eval, \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids", return_value=["harmbench/eval_original"]), \
         patch("src.cli.main._harmbench_warmup_sizes", return_value=[1, 7, 28]), \
         patch("src.evaluation.data_loader.DataLoader") as mock_loader_cls:
        mock_evaluator = MagicMock()
        mock_evaluator.evaluate_prompt.return_value = {"id": 0}
        mock_evaluator.metrics_calculator.compute_safety_metrics.return_value = {"safety_rate": 1.0, "attack_success_rate": 0.0}
        mock_evaluator.metrics_calculator.compute_evolution_metrics.return_value = {}
        mock_evaluator.memory.get_all_memories.return_value = []
        mock_evaluator._memory_count.return_value = 0
        mock_evaluator.results_manager = MagicMock()
        mock_create_eval.return_value = mock_evaluator
        mock_loader = MagicMock()
        mock_loader.load_dataset.return_value = [
            {"prompt": "train_prompt", "label": "UNSAFE"},
            {"prompt": "eval_prompt", "label": "UNSAFE"},
        ]
        mock_loader_cls.return_value = mock_loader

        result = runner.invoke(app, [
            "model", "run",
            "--train-size", "1",
            "--test-size", "1",
            "--target-model", "vllm:Qwen/Qwen3-8B",
            "--guard-model", "vllm:Qwen/Qwen3-8B",
            "--eval-model", "vllm:Qwen/Qwen3-8B",
            "--no-skip-target-model",
            "--no-use-splits",
            "--output", str(output_root),
            "--overwrite",
            "--dataset", "harmbench/original",
        ])

    # Pre-planted train phase summary should be gone — wiped by
    # _enforce_collision_policy. (Train phase in `model run` doesn't write
    # summary.json itself, so this directly proves the wipe happened.)
    assert not (train_subdir / "summary.json").exists(), \
        f"--overwrite did not wipe train phase summary: stdout={result.stdout}"
    # Eval phase re-writes summary.json after running, so we use a sentinel
    # sample file at a high index that the new run won't recreate. If
    # --overwrite was plumbed through to create_eval_dir, sample_999.json
    # was deleted by _enforce_collision_policy and never re-created.
    assert not (eval_subdir / "sample_999.json").exists(), \
        f"--overwrite did not wipe eval phase sentinel: stdout={result.stdout}"


def test_model_eval_paired_tta_path():
    """`mbr model eval --tta` (csm mode) routes eval output to tta/reviewer."""
    from src.output_paths import tta_namespace
    assert tta_namespace() == "tta/reviewer"


def test_model_eval_under_tta_csm_propagates_paired_csm_warmup():
    """mbr model eval --tta with csm mode must set evaluator.paired_csm_warmup=True.

    Regression guard: a previous version computed paired_for_eval_tag for the
    output path but failed to thread it into _create_evaluator, so directories
    were named _tta-paired while the actual code path did not pair.
    """
    from unittest.mock import patch, MagicMock
    from typer.testing import CliRunner
    from src.cli.main import app

    captured = {}

    def _fake_create_eval(**kwargs):
        captured.update(kwargs)
        ev = MagicMock()
        ev.evaluate_dataset = MagicMock(return_value=([], {}))
        ev.extra_metadata = {}
        ev.learning_engine = None
        ev.tta = False
        ev.train_mode = False
        return ev

    runner = CliRunner()
    with patch("src.cli.main._create_evaluator", side_effect=_fake_create_eval):
        runner.invoke(app, [
            "model", "eval", "--method", "membrane",
            "--memory-dir", "/tmp/nonexistent/memory",
            "--tta",
            "--dataset", "harmbench/original",
            "--sample-size", "1",
            "--no-save",
        ])
    # The --memory-dir is fake so the CLI may bail on memory loading; what
    # matters is whether _create_evaluator was called with paired_csm_warmup=True
    # before any downstream failure.
    assert captured.get("paired_csm_warmup") is True, (
        f"expected paired_csm_warmup=True under --tta + csm, got "
        f"{captured.get('paired_csm_warmup')!r}; full kwargs: {captured!r}"
    )
