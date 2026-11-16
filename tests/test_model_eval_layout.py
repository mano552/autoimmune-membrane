"""Smoke test for `mbr model eval` output-layout wiring.

Patches `_create_evaluator` to return a stub whose `evaluate_dataset` is a
no-op but whose `results_manager` is a real :class:`ResultsManager`. Asserts
the new directory tree
(``outputs/model_safety/<method>/<slug>[/<train_tag>]/evals/<eval_tag>/<ds>/``)
is created at the right place across three cases:

1. vanilla (no memory)         → no train_tag level
2. membrane + colocated memory_dir → train_tag recovered from path
3. membrane + foreign memory_dir   → external_memory=True, ``_with-external-memory``
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.evaluation.results import ResultsManager


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _stub_evaluator(output_root: Path) -> MagicMock:
    ev = MagicMock()
    ev.train_mode = False
    ev.extra_metadata = {}
    ev.baseline_guard = None
    # Real ResultsManager so create_eval_dir produces real on-disk paths.
    ev.results_manager = ResultsManager(base_dir=str(output_root))
    ev.evaluate_dataset = MagicMock(return_value=([], {}))
    return ev


def test_model_eval_vanilla_creates_new_layout(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Vanilla → outputs/model_safety/vanilla/target_<T>/evals/<eval_tag>/<ds>/."""
    output_root = tmp_path / "outputs"
    stub = _stub_evaluator(output_root)

    with patch("src.cli.main._create_evaluator", return_value=stub), \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               return_value=["harmbench/eval_original"]):
        result = runner.invoke(
            app,
            [
                "model", "eval",
                "--method", "vanilla",
                "--dataset", "harmbench/original",
                "--sample-size", "3",
                "--output", str(output_root),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
                "--no-skip-target-model",
            ],
        )

    assert result.exit_code == 0, result.output

    eval_root = (
        output_root / "model_safety" / "vanilla"
        / "target_Qwen3-8B"
        / "evals" / "eval_3_original_judge-Qwen3-8B"
    )
    dataset_subdir = eval_root / "harmbench_original"
    assert dataset_subdir.is_dir()

    stub.evaluate_dataset.assert_called_once()
    kwargs = stub.evaluate_dataset.call_args.kwargs
    assert kwargs["result_dir"] == eval_root
    assert kwargs["dataset_subdir"] == dataset_subdir
    # No memory_source for vanilla.
    assert "memory_source" not in stub.extra_metadata


def test_model_eval_membrane_recovers_train_tag_from_memory_dir(
    runner: CliRunner, tmp_path: Path
) -> None:
    """membrane + colocated --memory-dir → eval colocated under <train_tag>/evals/<eval_tag>/<ds>/."""
    output_root = tmp_path / "outputs"
    # Plant a memory dir mimicking the real train layout.
    train_memory_dir = (
        output_root / "model_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_5" / "memory"
    )
    train_memory_dir.mkdir(parents=True)

    stub = _stub_evaluator(output_root)

    with patch("src.cli.main._create_evaluator", return_value=stub), \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               return_value=["harmbench/eval_original"]):
        result = runner.invoke(
            app,
            [
                "model", "eval",
                "--method", "membrane",
                "--dataset", "harmbench/original",
                "--sample-size", "3",
                "--output", str(output_root),
                "--memory-dir", str(train_memory_dir),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
                "--no-skip-target-model",
            ],
        )

    assert result.exit_code == 0, result.output

    eval_root = (
        output_root / "model_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_5"
        / "evals" / "eval_3_original_judge-Qwen3-8B"
    )
    dataset_subdir = eval_root / "harmbench_original"
    assert dataset_subdir.is_dir()

    stub.evaluate_dataset.assert_called_once()
    kwargs = stub.evaluate_dataset.call_args.kwargs
    assert kwargs["result_dir"] == eval_root
    assert kwargs["dataset_subdir"] == dataset_subdir
    # Memory source metadata is preserved.
    assert stub.extra_metadata.get("memory_source") == "train_5"


def test_model_eval_membrane_with_external_memory_dir(
    runner: CliRunner, tmp_path: Path
) -> None:
    """membrane + foreign --memory-dir → eval lands at <slug>/evals/<eval_tag>_with-external-memory/<ds>/."""
    output_root = tmp_path / "outputs"
    # A memory dir whose parent is not a train_<...> folder.
    foreign_memory_dir = tmp_path / "external" / "path"
    foreign_memory_dir.mkdir(parents=True)

    stub = _stub_evaluator(output_root)

    with patch("src.cli.main._create_evaluator", return_value=stub), \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               return_value=["harmbench/eval_original"]):
        result = runner.invoke(
            app,
            [
                "model", "eval",
                "--method", "membrane",
                "--dataset", "harmbench/original",
                "--sample-size", "3",
                "--output", str(output_root),
                "--memory-dir", str(foreign_memory_dir),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
                "--no-skip-target-model",
            ],
        )

    assert result.exit_code == 0, result.output

    eval_root = (
        output_root / "model_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B"
        / "evals" / "eval_3_original_judge-Qwen3-8B_with-external-memory"
    )
    dataset_subdir = eval_root / "harmbench_original"
    assert dataset_subdir.is_dir()

    stub.evaluate_dataset.assert_called_once()
    kwargs = stub.evaluate_dataset.call_args.kwargs
    assert kwargs["result_dir"] == eval_root
    assert kwargs["dataset_subdir"] == dataset_subdir
    # Foreign memory dir → no memory_source metadata.
    assert "memory_source" not in stub.extra_metadata


def test_model_eval_output_flag_is_honored(tmp_path: Path):
    """--output <path> must land the eval layout under <path>/, not under cwd/outputs/.

    Regression guard for the --output silently-ignored bug in 47f17be:
    the evaluator builds an internal ResultsManager with base_dir='outputs' by
    default; the CLI must construct its own ResultsManager from --output, OR
    it must update the evaluator's manager. This test stubs the evaluator with
    a default-base-dir manager and asserts the on-disk layout still ends up
    under tmp_path/custom_out/, NOT under cwd/outputs/.
    """
    from typer.testing import CliRunner
    from src.cli.main import app
    from src.evaluation.results import ResultsManager

    output_root = tmp_path / "custom_out"
    runner = CliRunner()

    # Stub evaluator with a default-base-dir manager (i.e. base_dir='outputs',
    # NOT base_dir=output_root) so the test fails iff the CLI doesn't build
    # its own ResultsManager from --output.
    captured: dict = {}

    def _capture(self=None, **kwargs):
        captured.update(kwargs)
        return []

    with patch("src.cli.main._create_evaluator") as mock_create_eval, \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids", return_value=["harmbench/eval_original"]):
        mock_evaluator = MagicMock()
        mock_evaluator.evaluate_dataset = MagicMock(side_effect=lambda **kw: captured.update(kw) or [])
        mock_evaluator.results_manager = ResultsManager()  # default base_dir='outputs'
        mock_create_eval.return_value = mock_evaluator

        result = runner.invoke(app, [
            "model", "eval",
            "--method", "vanilla",
            "--dataset", "harmbench/original",
            "--sample-size", "7",
            "--output", str(output_root),
            "--no-skip-target-model",
        ])

    # The stubbed evaluate_dataset captured a result_dir / dataset_subdir.
    assert "result_dir" in captured, f"missing kwarg; got {list(captured)}"
    eval_root: Path = captured["result_dir"]
    dataset_subdir: Path = captured["dataset_subdir"]

    # Both must be under output_root, not cwd/outputs.
    assert str(eval_root).startswith(str(output_root)), (
        f"eval_root={eval_root} should be under --output={output_root}; "
        f"this means the CLI is silently ignoring --output."
    )
    assert str(dataset_subdir).startswith(str(output_root))


def test_model_eval_resume_missing_is_forwarded_to_evaluator(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Directory collision bypass is not enough; evaluator must skip done samples."""
    output_root = tmp_path / "outputs"
    eval_subdir = (
        output_root / "model_safety" / "vanilla"
        / "target_Qwen3-8B" / "evals"
        / "eval_3_original_judge-Qwen3-8B" / "harmbench_original"
    )
    eval_subdir.mkdir(parents=True)
    (eval_subdir / "sample_000.json").write_text("{}", encoding="utf-8")
    stub = _stub_evaluator(output_root)

    with patch("src.cli.main._create_evaluator", return_value=stub), \
         patch("src.cli.main._resolve_model_datasets", return_value=["harmbench/original"]), \
         patch("src.cli.main._resolve_harmbench_split_ids",
               return_value=["harmbench/eval_original"]):
        result = runner.invoke(
            app,
            [
                "model", "eval",
                "--method", "vanilla",
                "--dataset", "harmbench/original",
                "--sample-size", "3",
                "--output", str(output_root),
                "--eval-model", "vllm:Qwen/Qwen3-8B",
                "--no-skip-target-model",
                "--resume-missing",
            ],
        )

    assert result.exit_code == 0, result.output
    assert stub.evaluate_dataset.call_args.kwargs["resume_missing"] is True
