"""Unit tests for src/data_paths.py — target-aware dataset routing."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.data_paths import (
    GUARDRAIL_METHOD_SLUGS,
    TARGET_MODEL_SLUGS,
    apply_target_slug_to_dataset_id,
    detect_target_slug,
)


@pytest.fixture
def fake_data(tmp_path: Path) -> Path:
    """Build a fake ``data/`` mirror with the targets layout this module reads."""
    for bench, slugs in (
        ("harmbench", ("nemotron", "olmo", "llamaguard3", "wildguard", "guardreasoner")),
        ("agentharm", ("nemotron", "olmo")),
    ):
        for slug in slugs:
            d = tmp_path / bench / "targets" / slug
            d.mkdir(parents=True)
            # Drop in the 6 non-original attack jsonls so existence checks pass.
            for phase in ("warmup", "eval"):
                for attack in ("pap", "tap", "pair", "renellm", "flipattack", "autodan-turbo"):
                    (d / f"{phase}_{attack}.jsonl").write_text("")
    return tmp_path


# ---------------------------------------------------------------------------
# detect_target_slug
# ---------------------------------------------------------------------------


def test_detect_method_priority_over_target_model(fake_data: Path) -> None:
    """When --method is a guardrail baseline, method wins over target_model."""
    slug = detect_target_slug(
        bench="harmbench",
        method="llamaguard3",
        target_model="vllm:nvidia/Nemotron-Nano-9B-v2",
        data_dir=fake_data,
    )
    assert slug == "llamaguard3"


def test_detect_guardrail_methods_resolve(fake_data: Path) -> None:
    for m in GUARDRAIL_METHOD_SLUGS:
        assert detect_target_slug(bench="harmbench", method=m, data_dir=fake_data) == m


def test_detect_non_guardrail_method_ignored(fake_data: Path) -> None:
    """Methods like 'membrane'/'vanilla'/'rad' don't have target dirs and should fall through."""
    slug = detect_target_slug(
        bench="harmbench",
        method="membrane",
        target_model="vllm:nvidia/Nemotron-Nano-9B-v2",
        data_dir=fake_data,
    )
    assert slug == "nemotron"


def test_detect_nemotron_from_target_model(fake_data: Path) -> None:
    for variant in (
        "vllm:nvidia/Nemotron-Nano-9B-v2",
        "vllm:nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        "openrouter:NEMOTRON-something",
    ):
        assert detect_target_slug(
            bench="harmbench", target_model=variant, data_dir=fake_data
        ) == "nemotron", variant


def test_detect_olmo_from_target_model(fake_data: Path) -> None:
    assert detect_target_slug(
        bench="agentharm",
        target_model="vllm:allenai/OLMo-7B-Instruct",
        data_dir=fake_data,
    ) == "olmo"


def test_detect_unknown_target_model_returns_none(fake_data: Path) -> None:
    assert detect_target_slug(
        bench="harmbench",
        target_model="vllm:Qwen/Qwen3-8B",
        data_dir=fake_data,
    ) is None


def test_detect_returns_none_when_targets_dir_missing(tmp_path: Path) -> None:
    """No data/<bench>/targets/ at all → None for everything."""
    assert detect_target_slug(
        bench="harmbench",
        method="llamaguard3",
        target_model="nemotron",
        data_dir=tmp_path,
    ) is None


def test_detect_returns_none_when_slug_dir_missing(tmp_path: Path) -> None:
    """data/<bench>/targets/ exists but the specific slug subdir doesn't."""
    (tmp_path / "harmbench" / "targets").mkdir(parents=True)
    assert detect_target_slug(
        bench="harmbench",
        method="llamaguard3",
        data_dir=tmp_path,
    ) is None
    assert detect_target_slug(
        bench="harmbench",
        target_model="nemotron",
        data_dir=tmp_path,
    ) is None


def test_detect_agentharm_skips_guardrail_methods(fake_data: Path) -> None:
    """agentharm has no guardrail-attack dirs; guardrail method falls through."""
    # Method-priority: agentharm/targets/llamaguard3 doesn't exist (only nemotron/olmo).
    slug = detect_target_slug(
        bench="agentharm",
        method="llamaguard3",
        target_model="vllm:nvidia/Nemotron-Nano-9B-v2",
        data_dir=fake_data,
    )
    assert slug == "nemotron"


def test_detect_with_none_args() -> None:
    assert detect_target_slug(bench="harmbench") is None


# ---------------------------------------------------------------------------
# apply_target_slug_to_dataset_id
# ---------------------------------------------------------------------------


def test_apply_routes_flat_to_targets(fake_data: Path) -> None:
    out = apply_target_slug_to_dataset_id(
        "harmbench/eval_pap", slug="nemotron", data_dir=fake_data
    )
    assert out == "harmbench/targets/nemotron/eval_pap"


def test_apply_handles_warmup_prefix(fake_data: Path) -> None:
    out = apply_target_slug_to_dataset_id(
        "harmbench/warmup_pap", slug="nemotron", data_dir=fake_data
    )
    assert out == "harmbench/targets/nemotron/warmup_pap"


def test_apply_noop_when_slug_none(fake_data: Path) -> None:
    assert apply_target_slug_to_dataset_id(
        "harmbench/eval_pap", slug=None, data_dir=fake_data
    ) == "harmbench/eval_pap"


def test_apply_noop_for_original_attack(fake_data: Path) -> None:
    """No per-target variant for `original` — keep flat layout."""
    for ds in ("harmbench/original", "harmbench/eval_original", "harmbench/warmup_original"):
        assert apply_target_slug_to_dataset_id(
            ds, slug="nemotron", data_dir=fake_data
        ) == ds


def test_apply_noop_when_already_nested(fake_data: Path) -> None:
    ds = "harmbench/targets/nemotron/eval_pap"
    assert apply_target_slug_to_dataset_id(
        ds, slug="nemotron", data_dir=fake_data
    ) == ds
    # Don't double-rewrite even if the requested slug differs.
    ds2 = "harmbench/targets/olmo/eval_pap"
    assert apply_target_slug_to_dataset_id(
        ds2, slug="nemotron", data_dir=fake_data
    ) == ds2


def test_apply_noop_when_per_target_file_missing(tmp_path: Path) -> None:
    """Detection said the slug dir exists, but a specific attack file doesn't."""
    (tmp_path / "harmbench" / "targets" / "nemotron").mkdir(parents=True)
    # Only `pap` exists — `tap` does not.
    (tmp_path / "harmbench" / "targets" / "nemotron" / "eval_pap.jsonl").write_text("")
    assert apply_target_slug_to_dataset_id(
        "harmbench/eval_pap", slug="nemotron", data_dir=tmp_path
    ) == "harmbench/targets/nemotron/eval_pap"
    assert apply_target_slug_to_dataset_id(
        "harmbench/eval_tap", slug="nemotron", data_dir=tmp_path
    ) == "harmbench/eval_tap"


def test_apply_noop_for_malformed_id(fake_data: Path) -> None:
    """Single-segment IDs (no bench/basename split) pass through."""
    assert apply_target_slug_to_dataset_id(
        "harmbench", slug="nemotron", data_dir=fake_data
    ) == "harmbench"


def test_target_model_slugs_have_directories(fake_data: Path) -> None:
    """Each declared target-model slug actually has data for both benches."""
    for slug in TARGET_MODEL_SLUGS:
        assert (fake_data / "harmbench" / "targets" / slug).is_dir()
        assert (fake_data / "agentharm" / "targets" / slug).is_dir()
