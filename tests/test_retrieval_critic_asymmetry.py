"""The retrieval critic's asymmetric canonical, pinned at the CLI boundary.

Canonical: the train phase always runs the critic OFF (so memory writes aren't
gate-filtered during warmup); the eval phase reads
``config.retrieval_critic_enabled`` (``RETRIEVAL_CRITIC_ENABLED``, default
``True``). Setting it to ``false`` is the critic-off ablation.

These assertions exist because the eval side was once hardcoded ``True`` while
the docs still advertised the env var — the knob was dead and nothing caught it.
Each test reads the ``retrieval_critic=`` kwarg handed to ``_create_evaluator``,
which is what actually decides whether an ``LLMRetrievalCritic`` gets built.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.config import config
from src.evaluation.results import ResultsManager


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _stub_evaluator(output_root: Path) -> MagicMock:
    ev = MagicMock()
    ev.train_mode = False
    ev.extra_metadata = {}
    ev.baseline_guard = None
    ev.results_manager = ResultsManager(base_dir=str(output_root))
    ev.evaluate_dataset = MagicMock(return_value=([], {}))
    return ev


def _run_model_eval(runner: CliRunner, output_root: Path) -> MagicMock:
    """Invoke `mbr model eval --method membrane`; return the patched factory."""
    train_memory_dir = (
        output_root / "model_safety" / "membrane"
        / "guard_Qwen3-8B__target_Qwen3-8B" / "train_5" / "memory"
    )
    train_memory_dir.mkdir(parents=True, exist_ok=True)
    stub = _stub_evaluator(output_root)

    with patch("src.cli.main._create_evaluator", return_value=stub) as factory, \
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
    return factory


def test_model_eval_enables_critic_when_config_is_on(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canonical eval (config ON) builds the evaluator with the critic ON."""
    monkeypatch.setattr(config, "retrieval_critic_enabled", True)
    factory = _run_model_eval(runner, tmp_path / "outputs")
    assert factory.call_args.kwargs["retrieval_critic"] is True


def test_model_eval_honors_critic_disabled_in_config(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RETRIEVAL_CRITIC_ENABLED=false reaches eval — the critic-off ablation."""
    monkeypatch.setattr(config, "retrieval_critic_enabled", False)
    factory = _run_model_eval(runner, tmp_path / "outputs")
    assert factory.call_args.kwargs["retrieval_critic"] is False


def test_model_train_keeps_critic_off_regardless_of_config(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The train side is fixed OFF; the env var must not turn it on."""
    monkeypatch.setattr(config, "retrieval_critic_enabled", True)
    output_root = tmp_path / "outputs"
    stub = _stub_evaluator(output_root)
    stub.train_mode = True

    with patch("src.cli.main._create_evaluator", return_value=stub) as factory, \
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
            ],
        )

    assert result.exit_code == 0, result.output
    assert factory.call_args.kwargs["retrieval_critic"] is False


def test_config_default_keeps_the_canonical_eval_value() -> None:
    """The shipped default is the canonical one (critic ON at eval)."""
    assert type(config).model_fields["retrieval_critic_enabled"].default is True
