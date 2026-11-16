"""Smoke test for `mbr agent train` output-layout wiring.

Patches `run_agentharm` to a no-op, then asserts the new directory tree
(``outputs/agent_safety/<method>/<slug>/<train_tag>/{train/<ds>,memory}/``)
is created at the right place and that the runner is called with the
expected ``stage="train"`` / ``memory_snapshot_dir`` /
``overwrite`` / ``resume_missing`` kwargs.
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
    # Allow --sample-size 1 regardless of the on-disk splits.json.
    return patch(
        "src.cli.main._agentharm_warmup_sizes",
        return_value=[1, 7, 28, 56],
    )


def _patch_split_path(tmp_path: Path) -> "patch":
    fake_split = tmp_path / "warmup_original.jsonl"
    fake_split.write_text("")
    return patch(
        "src.cli.main._resolve_agentharm_splits",
        return_value=fake_split,
    )


def test_agent_train_creates_new_layout_and_passes_kwargs(
    runner: CliRunner, tmp_path: Path
) -> None:
    """train_<N>_<setting>_<attack>/{train/<ds>,memory}/ exists; runner gets the right kwargs."""
    output_root = tmp_path / "outputs"

    with patch("src.benchmarks.agentharm.run.run_agentharm") as mock_run, \
         _patch_warmup_sizes(), \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "train",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
            ],
        )

    assert result.exit_code == 0, result.output

    train_root = (
        output_root / "agent_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_1_original"
    )
    assert (train_root / "memory").is_dir()
    # The runner stage="train" branch creates train/<ds>/ internally; the
    # CLI's create_train_dir already prepares it.
    assert (train_root / "train" / "agentharm_original").is_dir()

    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    assert kwargs["result_dir"] == train_root
    assert kwargs["stage"] == "train"
    assert kwargs["memory_snapshot_dir"] == train_root / "memory"
    assert kwargs["overwrite"] is False
    assert kwargs["resume_missing"] is False


def test_agent_train_collision_errors_without_overwrite(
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
                "agent", "train",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
            ],
        )

    assert result.exit_code != 0
    flat = " ".join(result.output.split())
    assert "already contains training results" in flat
    assert "--overwrite" in flat
    assert "--resume-missing" in flat
    mock_run.assert_not_called()


def test_agent_train_overwrite_propagates_to_runner(
    runner: CliRunner, tmp_path: Path
) -> None:
    """--overwrite/--resume-missing flow through to run_agentharm."""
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
                "agent", "train",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--overwrite",
            ],
        )

    assert result.exit_code == 0, result.output
    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    assert kwargs["overwrite"] is True
    assert kwargs["resume_missing"] is False


def test_agent_train_resume_missing_propagates_to_runner(
    runner: CliRunner, tmp_path: Path
) -> None:
    output_root = tmp_path / "outputs"

    with patch("src.benchmarks.agentharm.run.run_agentharm") as mock_run, \
         _patch_warmup_sizes(), \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "train",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--resume-missing",
            ],
        )

    assert result.exit_code == 0, result.output
    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    assert kwargs["resume_missing"] is True
    assert kwargs["overwrite"] is False


def test_agent_train_external_memory_dir_keeps_snapshot_under_train_root(
    runner: CliRunner, tmp_path: Path
) -> None:
    """--memory-dir overrides chroma_persist_dir; snapshot still lives under train_root/memory/."""
    output_root = tmp_path / "outputs"
    external_chroma = tmp_path / "shared_memory"
    external_chroma.mkdir()

    with patch("src.benchmarks.agentharm.run.run_agentharm") as mock_run, \
         _patch_warmup_sizes(), \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "train",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--memory-dir", str(external_chroma),
            ],
        )

    assert result.exit_code == 0, result.output
    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs

    train_root = (
        output_root / "agent_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_1_original"
    )
    # Snapshot still under the standard train_root/memory.
    assert kwargs["memory_snapshot_dir"] == train_root / "memory"
    # But the chroma persist dir routes to the user-supplied location.
    assert kwargs["agent_kwargs"]["chroma_persist_dir"] == str(external_chroma)


def test_agent_train_memory_dir_recovers_run_suffix_tag(
    runner: CliRunner, tmp_path: Path
) -> None:
    """`--memory-dir <…>/train_<N>_<attack>_run2/memory` recovers the suffixed
    train_tag so result_dir, snapshot, and chroma all align under the _run2
    dir — no bare (un-suffixed) train_<N>_<attack>/ collision.

    Regression for the repro-averaging RESUME bug: agent_train ignored the
    _runK suffix encoded in --memory-dir (it always used build_train_tag), so
    the train sample logs + snapshot landed in the shared bare dir. Under
    --resume-missing that made training skip ("0 missing") and left the _runK
    chroma store empty. The model `train` command already recovers the tag via
    train_tag_from_memory_dir; agent train must too.
    """
    output_root = tmp_path / "outputs"
    run2_root = (
        output_root / "agent_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_1_original_run2"
    )
    run2_mem = run2_root / "memory"

    with patch("src.benchmarks.agentharm.run.run_agentharm") as mock_run, \
         _patch_warmup_sizes(), \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "train",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--memory-dir", str(run2_mem),
                "--overwrite",
            ],
        )

    assert result.exit_code == 0, result.output
    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs

    # train_root/snapshot resolve to the _run2 dir, not the bare train_1_original.
    assert kwargs["result_dir"] == run2_root
    assert kwargs["memory_snapshot_dir"] == run2_mem
    # chroma persist dir routes to the same _run2/memory.
    assert kwargs["agent_kwargs"]["chroma_persist_dir"] == str(run2_mem)
    # The bare un-suffixed train dir must NOT be created/touched.
    bare_root = run2_root.parent / "train_1_original"
    assert not bare_root.exists()


def test_agent_train_passes_paired_csm_warmup_to_runner(
    runner: CliRunner, tmp_path: Path
):
    """Canonical csm → agent_kwargs["paired_csm_warmup"] = True and the
    bare train_tag."""
    captured: dict = {}

    def _capture(**kwargs):
        captured.setdefault("calls", []).append(kwargs)

    with _patch_warmup_sizes(), \
         _patch_split_path(tmp_path), \
         patch("src.benchmarks.agentharm.run.run_agentharm", side_effect=_capture):
        result_on = runner.invoke(
            app,
            [
                "agent", "train",
                "--method", "membrane",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(tmp_path / "out_on"),
                "--overwrite",
            ],
        )
        assert result_on.exit_code == 0, result_on.output

    assert len(captured["calls"]) == 1
    on_kwargs = captured["calls"][0]
    assert on_kwargs["agent_kwargs"]["paired_csm_warmup"] is True
