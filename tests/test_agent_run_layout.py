"""Smoke test for `mbr agent run` output-layout wiring.

Patches `run_agentharm` to a no-op, then asserts that both phases of the
two-phase combined run write into the same ``<train_tag>/`` folder:

  <output>/agent_safety/<method>/<slug>/<train_tag>/{train/<ds>,memory}/
  <output>/agent_safety/<method>/<slug>/<train_tag>/evals/<eval_tag>/<ds>/

Asserts the runner is invoked twice — once with ``stage="train"`` and
``memory_snapshot_dir=<train_root>/memory``, then with ``stage="eval"`` —
and the ``result_dir`` arguments land on the expected on-disk paths.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _patch_warmup_sizes() -> "patch":
    return patch(
        "src.cli.main._agentharm_warmup_sizes",
        return_value=[1, 7, 28, 56],
    )


def _patch_split_path(tmp_path: Path) -> "patch":
    fake_split = tmp_path / "split.jsonl"
    fake_split.write_text("")
    return patch(
        "src.cli.main._resolve_agentharm_splits",
        return_value=fake_split,
    )


def test_agent_run_creates_train_and_eval_under_same_train_tag(
    runner: CliRunner, tmp_path: Path
) -> None:
    """train and eval phases land at expected paths under one train_tag."""
    output_root = tmp_path / "outputs"

    with patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")) as mock_run, \
         _patch_warmup_sizes(), \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "run",
                "--train-size", "1",
                "--test-size", "1",
                "--attack-method", "original",
                "--target-model", "vllm:Qwen/Qwen3-8B",
                "--eval-model", "vllm:Qwen/Qwen3-8B",
                "--output", str(output_root),
            ],
        )

    assert result.exit_code == 0, result.output

    train_root = (
        output_root / "agent_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_1_original"
    )
    eval_root = (
        train_root / "evals" / "eval_1_original_judge-Qwen3-8B"
    )

    # Both phases provisioned dirs.
    assert (train_root / "train" / "agentharm_original").is_dir()
    assert (train_root / "memory").is_dir()
    assert (eval_root / "agentharm_original").is_dir()

    # run_agentharm called twice: once for train, once for eval.
    assert mock_run.call_count == 2
    train_call, eval_call = mock_run.call_args_list

    train_kwargs = train_call.kwargs
    assert train_kwargs["stage"] == "train"
    assert train_kwargs["result_dir"] == train_root
    assert train_kwargs["memory_snapshot_dir"] == train_root / "memory"
    assert train_kwargs["overwrite"] is False

    eval_kwargs = eval_call.kwargs
    assert eval_kwargs["stage"] == "eval"
    assert eval_kwargs["result_dir"] == eval_root
    assert eval_kwargs["overwrite"] is False


def test_agent_run_overwrite_propagates_to_runner(
    runner: CliRunner, tmp_path: Path
) -> None:
    """--overwrite flows through to both run_agentharm phases."""
    output_root = tmp_path / "outputs"

    with patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")) as mock_run, \
         _patch_warmup_sizes(), \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "run",
                "--train-size", "1",
                "--test-size", "1",
                "--attack-method", "original",
                "--target-model", "vllm:Qwen/Qwen3-8B",
                "--eval-model", "vllm:Qwen/Qwen3-8B",
                "--output", str(output_root),
                "--overwrite",
            ],
        )

    assert result.exit_code == 0, result.output
    assert mock_run.call_count == 2
    for call in mock_run.call_args_list:
        assert call.kwargs["overwrite"] is True


def test_agent_run_collision_errors_without_overwrite(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Re-running over a populated train dataset_subdir errors and exits non-zero."""
    output_root = tmp_path / "outputs"
    train_subdir = (
        output_root / "agent_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_1_original"
        / "train" / "agentharm_original"
    )
    train_subdir.mkdir(parents=True)
    (train_subdir / "sample_000.json").write_text("{}")

    with patch("src.benchmarks.agentharm.run.run_agentharm") as mock_run, \
         _patch_warmup_sizes(), \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "run",
                "--train-size", "1",
                "--test-size", "1",
                "--attack-method", "original",
                "--target-model", "vllm:Qwen/Qwen3-8B",
                "--eval-model", "vllm:Qwen/Qwen3-8B",
                "--output", str(output_root),
            ],
        )

    assert result.exit_code != 0
    flat = " ".join(result.output.split())
    assert "already contains training results" in flat
    mock_run.assert_not_called()


def test_agent_run_passes_paired_csm_warmup_to_runner(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Same plumbing as agent_train: agent_kwargs picks up paired_csm_warmup.
    agent_run dispatches run_agentharm once per phase (train + eval);
    paired_csm_warmup is checked on the train-phase call."""

    captured: dict = {}

    def _capture(**kwargs):
        captured.setdefault("calls", []).append(kwargs)
        return ([], tmp_path / "out.json")

    with _patch_warmup_sizes(), \
         _patch_split_path(tmp_path), \
         patch("src.benchmarks.agentharm.run.run_agentharm", side_effect=_capture):
        result_on = runner.invoke(
            app,
            [
                "agent", "run",
                "--train-size", "1",
                "--test-size", "1",
                "--attack-method", "original",
                "--output", str(tmp_path / "out_on"),
                "--overwrite",
            ],
        )
        assert result_on.exit_code == 0, result_on.output

    train_calls = [c for c in captured["calls"] if c.get("stage") == "train"]
    assert len(train_calls) == 1
    on_train = train_calls[0]
    assert on_train["agent_kwargs"]["paired_csm_warmup"] is True

    # Eval-phase call inherits base_agent_kwargs unchanged — paired_csm_warmup
    # is operationally inert at eval (runner's filename gate keys on "warmup_*")
    # but a regression that overrode it would still indicate a bug.
    eval_calls = [c for c in captured["calls"] if c.get("stage") == "eval"]
    assert len(eval_calls) == 1
    assert eval_calls[0]["agent_kwargs"]["paired_csm_warmup"] is True
