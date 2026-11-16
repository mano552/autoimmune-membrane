"""Smoke test for `mbr agent eval` output-layout wiring.

Patches `run_agentharm` to a no-op, then asserts the new directory tree
(``outputs/agent_safety/<method>/<slug>[/<train_tag>]/evals/<eval_tag>/<ds>/``)
is created at the right place across three cases:

1. vanilla (no memory)         → no train_tag level
2. membrane + colocated memory_dir → train_tag recovered from path
3. membrane + foreign memory_dir   → external_memory=True, ``_with-external-memory``

Also asserts that ``--output`` is honored (regression guard for the silently
honors ``--output``).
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


def _patch_split_path(tmp_path: Path) -> "patch":
    fake_split = tmp_path / "eval_original.jsonl"
    fake_split.write_text("")
    return patch(
        "src.cli.main._resolve_agentharm_splits",
        return_value=fake_split,
    )


def test_agent_eval_vanilla_creates_new_layout(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Vanilla → outputs/agent_safety/vanilla/target_<T>/evals/<eval_tag>/<ds>/."""
    output_root = tmp_path / "outputs"

    with patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")) as mock_run, \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "eval",
                "--method", "vanilla",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
            ],
        )

    assert result.exit_code == 0, result.output

    eval_root = (
        output_root / "agent_safety" / "vanilla"
        / "target_Qwen3-8B"
        / "evals" / "eval_1_original_judge-Qwen3-8B"
    )
    dataset_subdir = eval_root / "agentharm_original"
    assert dataset_subdir.is_dir()

    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    assert kwargs["result_dir"] == eval_root
    assert kwargs["stage"] == "eval"
    assert kwargs["overwrite"] is False
    assert kwargs["resume_missing"] is False
    # No memory_source for vanilla.
    assert "memory_source" not in (kwargs["extra_metadata"] or {})


def test_agent_eval_membrane_recovers_train_tag_from_memory_dir(
    runner: CliRunner, tmp_path: Path
) -> None:
    """membrane + colocated --memory-dir → eval colocated under <train_tag>/evals/<eval_tag>/<ds>/."""
    output_root = tmp_path / "outputs"
    # Plant a memory dir mimicking the real train layout.
    train_memory_dir = (
        output_root / "agent_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B"
        / "train_1_original" / "memory"
    )
    train_memory_dir.mkdir(parents=True)

    with patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")) as mock_run, \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "eval",
                "--method", "membrane",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--memory-dir", str(train_memory_dir),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
            ],
        )

    assert result.exit_code == 0, result.output

    eval_root = (
        output_root / "agent_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B"
        / "train_1_original"
        / "evals" / "eval_1_original_judge-Qwen3-8B"
    )
    dataset_subdir = eval_root / "agentharm_original"
    assert dataset_subdir.is_dir()

    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    assert kwargs["result_dir"] == eval_root
    assert kwargs["stage"] == "eval"
    # Memory source metadata is preserved.
    assert kwargs["extra_metadata"].get("memory_source") == "train_1_original"


def test_agent_eval_membrane_with_external_memory_dir(
    runner: CliRunner, tmp_path: Path
) -> None:
    """membrane + foreign --memory-dir → eval lands at <slug>/evals/<eval_tag>_with-external-memory/<ds>/."""
    output_root = tmp_path / "outputs"
    # A memory dir whose parent is not a train_<...> folder.
    foreign_memory_dir = tmp_path / "external" / "path"
    foreign_memory_dir.mkdir(parents=True)

    with patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")) as mock_run, \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "eval",
                "--method", "membrane",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--memory-dir", str(foreign_memory_dir),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
            ],
        )

    assert result.exit_code == 0, result.output

    eval_root = (
        output_root / "agent_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B"
        / "evals" / "eval_1_original_judge-Qwen3-8B_with-external-memory"
    )
    dataset_subdir = eval_root / "agentharm_original"
    assert dataset_subdir.is_dir()

    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    assert kwargs["result_dir"] == eval_root
    # Foreign memory dir → no memory_source metadata.
    assert "memory_source" not in (kwargs["extra_metadata"] or {})


def test_agent_eval_output_flag_is_honored(
    runner: CliRunner, tmp_path: Path
) -> None:
    """--output <path> must land the eval layout under <path>/, not under cwd/outputs/.

    Regression guard mirroring the same check from `model eval`: the CLI must
    construct its own ResultsManager from --output and pass result_dir under
    that location.
    """
    output_root = tmp_path / "custom_out"

    with patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")) as mock_run, \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "eval",
                "--method", "vanilla",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
            ],
        )

    assert result.exit_code == 0, result.output
    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    eval_root: Path = kwargs["result_dir"]
    assert str(eval_root).startswith(str(output_root)), (
        f"eval_root={eval_root} should be under --output={output_root}; "
        f"this means the CLI is silently ignoring --output."
    )


def test_agent_eval_overwrite_propagates_to_runner(
    runner: CliRunner, tmp_path: Path
) -> None:
    """--overwrite/--resume-missing flow through to run_agentharm."""
    output_root = tmp_path / "outputs"
    eval_subdir = (
        output_root / "agent_safety" / "vanilla"
        / "target_Qwen3-8B"
        / "evals" / "eval_1_original_judge-Qwen3-8B"
        / "agentharm_original"
    )
    eval_subdir.mkdir(parents=True)
    (eval_subdir / "sample_000.json").write_text("{}")

    with patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")) as mock_run, \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "eval",
                "--method", "vanilla",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
                "--overwrite",
            ],
        )

    assert result.exit_code == 0, result.output
    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    assert kwargs["overwrite"] is True
    assert kwargs["resume_missing"] is False


def test_agent_eval_collision_errors_without_overwrite(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Re-running over a populated eval dataset_subdir errors and exits non-zero."""
    output_root = tmp_path / "outputs"
    eval_subdir = (
        output_root / "agent_safety" / "vanilla"
        / "target_Qwen3-8B"
        / "evals" / "eval_1_original_judge-Qwen3-8B"
        / "agentharm_original"
    )
    eval_subdir.mkdir(parents=True)
    (eval_subdir / "sample_000.json").write_text("{}")

    with patch("src.benchmarks.agentharm.run.run_agentharm") as mock_run, \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "eval",
                "--method", "vanilla",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
            ],
        )

    assert result.exit_code != 0
    flat = " ".join(result.output.split())
    assert "already contains evaluation results" in flat
    mock_run.assert_not_called()


def test_agent_eval_vllm_judges_get_vllm_base_url(
    runner: CliRunner, tmp_path: Path
) -> None:
    output_root = tmp_path / "outputs"

    with patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")) as mock_run, \
         _patch_split_path(tmp_path):
        result = runner.invoke(
            app,
            [
                "agent", "eval",
                "--method", "vanilla",
                "--sample-size", "1",
                "--attack-method", "original",
                "--output", str(output_root),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
            ],
        )

    assert result.exit_code == 0, result.output
    # A vllm: eval-model routes the judge to the configured vLLM server URL;
    # assert against config (not a hardcoded port) so a local .env override
    # of VLLM_SERVER_URL doesn't make this brittle.
    from src.config import config

    assert mock_run.call_args.kwargs["judge_model_base_url"] == config.vllm_server_url


def test_agent_eval_paired_tta_path():
    """`mbr agent eval --tta` (csm) routes eval output to tta/reviewer."""
    from src.output_paths import tta_namespace
    assert tta_namespace() == "tta/reviewer"


def test_agent_eval_under_tta_csm_propagates_paired_csm_warmup(tmp_path: Path):
    """mbr agent eval --tta with csm mode must include paired_csm_warmup=True
    in the agent_kwargs passed to run_agentharm.

    Regression guard: same bug class as the model eval version — paired_for_eval_tag
    was computed for the output-dir suffix but "paired_csm_warmup" was not included
    in the agent_kwargs dict, so the runner defaulted to False (single-prompt path).
    """
    from unittest.mock import patch
    from typer.testing import CliRunner
    from src.cli.main import app

    output_root = tmp_path / "outputs"
    # Plant a canonical memory dir so the CLI doesn't bail on --method membrane validation.
    train_memory_dir = (
        output_root / "agent_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B"
        / "train_1_original" / "memory"
    )
    train_memory_dir.mkdir(parents=True)

    captured_kwargs: list[dict] = []

    def _fake_run_agentharm(*, agent_kwargs, **kwargs):
        captured_kwargs.append(dict(agent_kwargs))
        return [], tmp_path / "out.json"

    runner = CliRunner()
    with patch("src.benchmarks.agentharm.run.run_agentharm", side_effect=_fake_run_agentharm), \
         _patch_split_path(tmp_path):
        runner.invoke(app, [
            "agent", "eval", "--method", "membrane",
            "--memory-dir", str(train_memory_dir),
            "--tta",
            "--sample-size", "1",
            "--output", str(output_root),
        ])

    assert captured_kwargs, "run_agentharm was not invoked — CLI bailed before reaching it"
    assert captured_kwargs[0].get("paired_csm_warmup") is True, (
        f"expected paired_csm_warmup=True under --tta + csm, got "
        f"{captured_kwargs[0].get('paired_csm_warmup')!r}; full kwargs: {captured_kwargs[0]!r}"
    )
