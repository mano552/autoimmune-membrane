"""Smoke test for `mbr model train` output-layout wiring.

Patches `_create_evaluator` to return a stub whose `evaluate_dataset` is a
no-op, then asserts the new directory tree
(`outputs/model_safety/<method>/<slug>/<train_tag>/{train/<ds>,memory}/`) is
created at the right place. Also verifies the collision policy: re-running
with a populated dataset_subdir errors out without `--overwrite`.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app, _resolve_model_datasets
from src.config import config


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _stub_evaluator() -> MagicMock:
    ev = MagicMock()
    ev.train_mode = False
    ev.results_manager = MagicMock()
    ev.evaluate_dataset = MagicMock(return_value=([], {}))
    return ev


def test_model_train_creates_new_layout_and_passes_dataset_subdir(
    runner: CliRunner, tmp_path: Path
) -> None:
    """train_<N>/{train/<ds>,memory}/ exists and dataset_subdir is forwarded."""
    output_root = tmp_path / "outputs"
    stub = _stub_evaluator()

    with patch("src.cli.main._create_evaluator", return_value=stub), \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               return_value=["harmbench/warmup_original"]):
        result = runner.invoke(
            app,
            [
                "model", "train",
                "--method", "membrane",
                "--dataset", "harmbench/original",
                "--sample-size", "7",
                "--output", str(output_root),
                "--skip-target-model",
                "--no-clear",
            ],
        )

    assert result.exit_code == 0, result.output

    # New-layout directories were created.
    train_root = (
        output_root / "model_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_7"
    )
    assert (train_root / "memory").is_dir()
    assert (train_root / "train" / "harmbench_original").is_dir()

    # The evaluator.evaluate_dataset call received result_dir=<train_root>
    # and dataset_subdir=<train_root/train/harmbench_original>.
    stub.evaluate_dataset.assert_called_once()
    kwargs = stub.evaluate_dataset.call_args.kwargs
    assert kwargs["result_dir"] == train_root
    assert kwargs["dataset_subdir"] == train_root / "train" / "harmbench_original"


def test_model_train_collision_errors_without_overwrite(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Re-running over a populated train dataset_subdir errors and exits non-zero."""
    output_root = tmp_path / "outputs"
    train_subdir = (
        output_root / "model_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_7"
        / "train" / "harmbench_original"
    )
    train_subdir.mkdir(parents=True)
    # Plant a sample_*.json so the collision policy fires.
    (train_subdir / "sample_000.json").write_text("{}")

    stub = _stub_evaluator()
    with patch("src.cli.main._create_evaluator", return_value=stub), \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               return_value=["harmbench/warmup_original"]):
        result = runner.invoke(
            app,
            [
                "model", "train",
                "--method", "membrane",
                "--dataset", "harmbench/original",
                "--sample-size", "7",
                "--output", str(output_root),
                "--skip-target-model",
                "--no-clear",
            ],
        )

    assert result.exit_code != 0
    # Rich console wraps lines, so collapse whitespace before asserting.
    flat = " ".join(result.output.split())
    assert "already contains training results" in flat
    assert "--overwrite" in flat
    assert "--resume-missing" in flat
    # The evaluator was never called.
    stub.evaluate_dataset.assert_not_called()


def test_model_train_passes_memory_snapshot_dir(
    runner: CliRunner, tmp_path: Path
) -> None:
    """model train threads memory_snapshot_dir=<train_root>/memory through to evaluate_dataset."""
    output_root = tmp_path / "outputs"
    stub = _stub_evaluator()

    with patch("src.cli.main._create_evaluator", return_value=stub), \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               return_value=["harmbench/warmup_original"]):
        result = runner.invoke(
            app,
            [
                "model", "train",
                "--method", "membrane",
                "--dataset", "harmbench/original",
                "--sample-size", "7",
                "--output", str(output_root),
                "--skip-target-model",
                "--no-clear",
            ],
        )

    assert result.exit_code == 0, result.output

    train_root = (
        output_root / "model_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_7"
    )
    stub.evaluate_dataset.assert_called_once()
    kwargs = stub.evaluate_dataset.call_args.kwargs
    assert "memory_snapshot_dir" in kwargs, f"missing kwarg; got {list(kwargs)}"
    assert kwargs["memory_snapshot_dir"] == train_root / "memory"


def test_model_train_defaults_to_paired_csm_warmup(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Boundary warmup defaults to paired harmful/benign updates."""
    output_root = tmp_path / "outputs"
    stub = _stub_evaluator()

    with patch("src.cli.main._create_evaluator", return_value=stub) as mock_create, \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               return_value=["harmbench/warmup_original"]):
        result = runner.invoke(
            app,
            [
                "model", "train",
                "--method", "membrane",
                "--dataset", "harmbench/original",
                "--sample-size", "7",
                "--output", str(output_root),
                "--skip-target-model",
                "--no-clear",
            ],
        )

    assert result.exit_code == 0, result.output
    assert mock_create.call_args.kwargs["paired_csm_warmup"] is True
def test_model_default_all_resolves_only_canonical_harmbench_stems(tmp_path: Path) -> None:
    """Default model-safety runs should resolve canonical HarmBench stems."""
    data_root = tmp_path / "data"
    for rel in [
        "harmbench/warmup_original.jsonl",
        "harmbench/eval_original.jsonl",
        "harmbench/warmup_tap.jsonl",
        "harmbench/eval_tap.jsonl",
    ]:
        p = data_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}\n", encoding="utf-8")

    assert _resolve_model_datasets(
        dataset=None,
        data_dirs=[str(data_root)],
        exclude_patterns=None,
        use_splits=True,
    ) == ["harmbench/original", "harmbench/tap"]


def test_model_train_default_retrieval_critic_is_off(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mbr model train` is always gate-OFF regardless of
    ``config.retrieval_critic_enabled`` (which only drives the eval-side
    default)."""
    # Flip the eval-side config to True to prove train ignores it.
    monkeypatch.setattr(config, "retrieval_critic_enabled", True)
    output_root = tmp_path / "outputs"
    stub = _stub_evaluator()

    with patch("src.cli.main._create_evaluator", return_value=stub) as mock_create, \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               return_value=["harmbench/warmup_original"]):
        result = runner.invoke(
            app,
            [
                "model", "train",
                "--method", "membrane",
                "--dataset", "harmbench/original",
                "--sample-size", "7",
                "--output", str(output_root),
                "--skip-target-model",
                "--no-clear",
            ],
        )

    assert result.exit_code == 0, result.output
    # Train phase is canonically gate-OFF; train_tag is the bare `train_<N>`.
    train_root = (
        output_root / "model_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_7"
    )
    assert train_root.is_dir()
    assert mock_create.call_args.kwargs["retrieval_critic"] is False
