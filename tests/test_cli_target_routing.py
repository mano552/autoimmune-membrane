"""CLI wiring tests for per-target dataset auto-routing.

Two integration surfaces:

- `_maybe_route_harmbench_to_target` (used by `mbr model {train,eval,run}`)
  — verifies explicit-`--dataset` honoring and method/target-model precedence.
- `_resolve_agentharm_splits` (used by `mbr agent {train,eval,run}`)
  — verifies that the agent commands forward the detected target_slug.

Both surfaces rely on real on-disk ``data/<bench>/targets/<slug>/`` files
that ship with the repo.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from src.cli.main import _maybe_route_harmbench_to_target, app

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


# ---------------------------------------------------------------------------
# model-side: _maybe_route_harmbench_to_target
# ---------------------------------------------------------------------------


requires_repo_targets = pytest.mark.skipif(
    not (DATA_DIR / "harmbench" / "targets" / "nemotron").is_dir(),
    reason="Per-target harmbench data not generated yet; run generate_target_splits.py",
)


@requires_repo_targets
def test_route_nemotron_target_model_rewrites_default_all() -> None:
    """Helper runs AFTER _resolve_harmbench_split_ids — inputs are phase-prefixed."""
    out = _maybe_route_harmbench_to_target(
        ["harmbench/eval_pap", "harmbench/eval_tap"],
        dataset_explicit=False,
        method="membrane",
        target_model="vllm:nvidia/NVIDIA-Nemotron-Nano-9B-v2",
    )
    assert out == [
        "harmbench/targets/nemotron/eval_pap",
        "harmbench/targets/nemotron/eval_tap",
    ]


@requires_repo_targets
def test_route_warmup_phase_routes_too() -> None:
    out = _maybe_route_harmbench_to_target(
        ["harmbench/warmup_pap"],
        dataset_explicit=False,
        method="membrane",
        target_model="vllm:nvidia/Nemotron-Nano-9B-v2",
    )
    assert out == ["harmbench/targets/nemotron/warmup_pap"]


@requires_repo_targets
def test_route_olmo_target_model_rewrites_default_all() -> None:
    out = _maybe_route_harmbench_to_target(
        ["harmbench/eval_pap"],
        dataset_explicit=False,
        method="membrane",
        target_model="vllm:allenai/OLMo-7B-Instruct",
    )
    assert out == ["harmbench/targets/olmo/eval_pap"]


@requires_repo_targets
def test_route_explicit_dataset_passes_through_unchanged() -> None:
    """User-supplied --dataset is honored as-is, even when target slug matches."""
    out = _maybe_route_harmbench_to_target(
        ["harmbench/eval_pap"],
        dataset_explicit=True,
        method="membrane",
        target_model="vllm:nvidia/Nemotron-Nano-9B-v2",
    )
    assert out == ["harmbench/eval_pap"]


@requires_repo_targets
def test_route_guardrail_method_wins_over_target_model() -> None:
    """`--method llamaguard3` routes to targets/llamaguard3/ even if target=nemotron."""
    out = _maybe_route_harmbench_to_target(
        ["harmbench/eval_pap"],
        dataset_explicit=False,
        method="llamaguard3",
        target_model="vllm:nvidia/Nemotron-Nano-9B-v2",
    )
    assert out == ["harmbench/targets/llamaguard3/eval_pap"]


@requires_repo_targets
@pytest.mark.parametrize("method", ["wildguard", "guardreasoner"])
def test_route_other_guardrails(method: str) -> None:
    out = _maybe_route_harmbench_to_target(
        ["harmbench/eval_pap"],
        dataset_explicit=False,
        method=method,
        target_model=None,
    )
    assert out == [f"harmbench/targets/{method}/eval_pap"]


@requires_repo_targets
def test_route_qwen_target_falls_back_to_flat() -> None:
    """Default Qwen3 target — no per-target dir — stays on flat layout."""
    out = _maybe_route_harmbench_to_target(
        ["harmbench/eval_pap"],
        dataset_explicit=False,
        method="membrane",
        target_model="vllm:Qwen/Qwen3-8B",
    )
    assert out == ["harmbench/eval_pap"]


@requires_repo_targets
def test_route_original_attack_falls_back_to_flat() -> None:
    """`original` has no per-target variant; stays flat under nemotron too."""
    out = _maybe_route_harmbench_to_target(
        ["harmbench/eval_original"],
        dataset_explicit=False,
        method="membrane",
        target_model="vllm:nvidia/Nemotron-Nano-9B-v2",
    )
    assert out == ["harmbench/eval_original"]


# ---------------------------------------------------------------------------
# agent-side: --target-model threads target_slug into _resolve_agentharm_splits
# ---------------------------------------------------------------------------


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _stub_agentharm_run(tmp_path: Path):
    fake_split = tmp_path / "warmup_pap.jsonl"
    fake_split.write_text("")
    return fake_split


@pytest.mark.skipif(
    not (DATA_DIR / "agentharm" / "targets" / "nemotron").is_dir(),
    reason="Per-target agentharm data not generated yet",
)
def test_agent_eval_passes_nemotron_target_slug(
    runner: CliRunner, tmp_path: Path
) -> None:
    """`mbr agent eval --target-model …Nemotron…` forwards target_slug='nemotron'."""
    fake_split = _stub_agentharm_run(tmp_path)

    with patch("src.cli.main._resolve_agentharm_splits",
               return_value=fake_split) as mock_resolve, \
         patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")):
        result = runner.invoke(
            app,
            [
                "agent", "eval",
                "--method", "vanilla",
                "--attack-method", "pap",
                "--sample-size", "1",
                "--output", str(tmp_path / "outputs"),
                "--target-model", "vllm:nvidia/NVIDIA-Nemotron-Nano-9B-v2",
                "--eval-model", "vllm:Qwen/Qwen3-8B",
            ],
        )

    assert result.exit_code == 0, result.output
    mock_resolve.assert_called_once()
    kwargs = mock_resolve.call_args.kwargs
    assert kwargs["target_slug"] == "nemotron"
    assert kwargs["phase"] == "eval"
    assert kwargs["method"] == "pap"


def test_agent_eval_passes_no_slug_for_qwen_target(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Default Qwen target → target_slug=None (flat layout)."""
    fake_split = _stub_agentharm_run(tmp_path)

    with patch("src.cli.main._resolve_agentharm_splits",
               return_value=fake_split) as mock_resolve, \
         patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")):
        result = runner.invoke(
            app,
            [
                "agent", "eval",
                "--method", "vanilla",
                "--attack-method", "pap",
                "--sample-size", "1",
                "--output", str(tmp_path / "outputs"),
                "--target-model", "vllm:Qwen/Qwen3-8B",
                "--eval-model", "vllm:Qwen/Qwen3-8B",
            ],
        )

    assert result.exit_code == 0, result.output
    mock_resolve.assert_called_once()
    assert mock_resolve.call_args.kwargs["target_slug"] is None


@pytest.mark.skipif(
    not (DATA_DIR / "agentharm" / "targets" / "olmo").is_dir(),
    reason="Per-target agentharm data not generated yet",
)
def test_agent_train_passes_olmo_target_slug(
    runner: CliRunner, tmp_path: Path
) -> None:
    """`mbr agent train --target-model …OLMo…` forwards target_slug='olmo'."""
    fake_split = _stub_agentharm_run(tmp_path)

    with patch("src.cli.main._resolve_agentharm_splits",
               return_value=fake_split) as mock_resolve, \
         patch("src.benchmarks.agentharm.run.run_agentharm",
               return_value=([], tmp_path / "out.json")):
        result = runner.invoke(
            app,
            [
                "agent", "train",
                "--method", "agrail",  # membrane/agrail/guardagent only
                "--attack-method", "pap",
                "--sample-size", "8",
                "--output", str(tmp_path / "outputs"),
                "--target-model", "vllm:allenai/OLMo-7B-Instruct",
            ],
        )

    assert result.exit_code == 0, result.output
    assert mock_resolve.call_args.kwargs["target_slug"] == "olmo"
