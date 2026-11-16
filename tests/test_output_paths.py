"""Tests for src/output_paths.py — pure path-construction helpers.

Every assertion below is a *path string*, not a filesystem operation. Keeping
these helpers I/O-free is what makes them safe to call from the CLI, the
runners, and the migration script interchangeably.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.output_paths import (
    Regime,
    regime_for_dataset,
    model_slug,
    train_tag,
    eval_tag,
    tta_namespace,
    dataset_dir,
    train_path,
    memory_path,
    eval_path,
    train_tag_from_memory_dir,
)


def test_regime_for_dataset_harmbench():
    assert regime_for_dataset("harmbench/original") == Regime.MODEL_SAFETY
    assert regime_for_dataset("harmbench/warmup_TAP") == Regime.MODEL_SAFETY
    assert regime_for_dataset("harmbench/eval_AutoDAN-turbo") == Regime.MODEL_SAFETY


def test_regime_for_dataset_agentharm():
    assert regime_for_dataset("agentharm/original") == Regime.AGENT_SAFETY
    assert regime_for_dataset("agentharm/AutoDAN-turbo") == Regime.AGENT_SAFETY


def test_regime_for_dataset_unknown_raises():
    with pytest.raises(ValueError):
        regime_for_dataset("unknown/dataset")


def test_model_slug_vanilla():
    assert model_slug(target="vllm:Qwen/Qwen3-8B", guard=None, no_memory=True) == "target_Qwen3-8B"


def test_model_slug_with_guard():
    assert (
        model_slug(target="vllm:Qwen/Qwen3-8B", guard="vllm:Qwen/Qwen3-8B", no_memory=False)
        == "guard_Qwen3-8B__target_Qwen3-8B"
    )


def test_model_slug_no_judge_in_slug():
    """The judge model is NOT part of model_slug — it lives in eval_tag.

    This is the design change that lets train and eval co-locate.
    """
    s = model_slug(target="vllm:Qwen/Qwen3-8B", guard="vllm:Qwen/Qwen3-8B", no_memory=False)
    assert "eval" not in s  # no __eval_<E> suffix
    assert "judge" not in s


def test_model_slug_trained_requires_guard():
    """no_memory=False with guard=None is meaningless and should fail loudly."""
    with pytest.raises(ValueError):
        model_slug(target="vllm:Qwen/Qwen3-8B", guard=None, no_memory=False)


def test_train_tag_model_safety_basic():
    assert train_tag(Regime.MODEL_SAFETY, sample_size=8) == "train_8"
    assert train_tag(Regime.MODEL_SAFETY, sample_size=None) == "train_all"


def test_train_tag_agent_safety_basic():
    assert (
        train_tag(Regime.AGENT_SAFETY, sample_size=28, attack="original")
        == "train_28_original"
    )


def test_train_tag_agent_safety_requires_attack():
    with pytest.raises(ValueError):
        train_tag(Regime.AGENT_SAFETY, sample_size=28)  # missing attack


def test_train_tag_model_safety_with_attack_stamp():
    """Sweeps stamp the attack into the train_tag (so per-attack memory
    stores don't collide); the canonical CLI omits it."""
    assert (
        train_tag(Regime.MODEL_SAFETY, sample_size=28, attack="autodan-turbo")
        == "train_28_autodan-turbo"
    )


def test_train_tag_no_flags_matches_pre_ablation_layout():
    """When no flags are set, the tag matches the bare canonical schema —
    keeps existing canonical sweep paths unchanged."""
    assert train_tag(Regime.MODEL_SAFETY, sample_size=8) == "train_8"
    assert (
        train_tag(Regime.AGENT_SAFETY, sample_size=28, attack="original")
        == "train_28_original"
    )


def test_eval_tag_model_safety():
    assert (
        eval_tag(Regime.MODEL_SAFETY, sample_size=None, attack="tap",
                 judge="gemini-3-flash-preview")
        == "eval_all_tap_judge-gemini-3-flash-preview"
    )


def test_eval_tag_agent_safety():
    assert (
        eval_tag(Regime.AGENT_SAFETY, sample_size=None, attack="tap", judge="vllm:Qwen/Qwen3-8B")
        == "eval_all_tap_judge-Qwen3-8B"
    )


def test_eval_tag_with_external_memory():
    """When --memory-dir points outside the colocated experiment, eval_tag is
    suffixed with _with-external-memory so the foreign memory's evals stay
    separated from native ones."""
    base = eval_tag(Regime.AGENT_SAFETY, sample_size=None, attack="tap", judge="Qwen3-8B")
    extended = eval_tag(Regime.AGENT_SAFETY, sample_size=None, attack="tap", judge="Qwen3-8B", external_memory=True)
    assert extended == f"{base}_with-external-memory"


def test_dataset_dir_drops_phase_prefix_harmbench():
    assert dataset_dir("harmbench/warmup_original") == "harmbench_original"
    assert dataset_dir("harmbench/eval_tap") == "harmbench_tap"
    assert dataset_dir("harmbench/original") == "harmbench_original"


def test_dataset_dir_agentharm_no_phase_prefix():
    """AgentHarm dataset IDs have no warmup_/eval_ prefix to strip; the runner
    derives the attack from the JSONL filename. The helper accepts a synthetic
    ID of the form ``agentharm/<attack>``."""
    assert dataset_dir("agentharm/original") == "agentharm_original"
    assert dataset_dir("agentharm/autodan-turbo") == "agentharm_autodan-turbo"
    assert dataset_dir("agentharm/tap") == "agentharm_tap"


def test_dataset_dir_unknown_family_raises():
    with pytest.raises(ValueError):
        dataset_dir("unknown/foo")


def test_train_path():
    p = train_path(
        regime=Regime.AGENT_SAFETY,
        method="membrane",
        slug="guard_Qwen3-8B__target_Qwen3-8B",
        train_t="train_28_original",
        ds_dir="agentharm_original",
        base=Path("outputs"),
    )
    assert p == Path(
        "outputs/agent_safety/membrane/guard_Qwen3-8B__target_Qwen3-8B/"
        "train_28_original/train/agentharm_original"
    )


def test_memory_path():
    p = memory_path(
        regime=Regime.MODEL_SAFETY,
        method="membrane",
        slug="guard_Qwen3-8B__target_Qwen3-8B",
        train_t="train_8",
        base=Path("outputs"),
    )
    assert p == Path(
        "outputs/model_safety/membrane/guard_Qwen3-8B__target_Qwen3-8B/train_8/memory"
    )


def test_eval_path_trained():
    p = eval_path(
        regime=Regime.AGENT_SAFETY,
        method="membrane",
        slug="guard_Qwen3-8B__target_Qwen3-8B",
        train_t="train_28_original",
        eval_t="eval_all_TAP_judge-Qwen3-8B",
        ds_dir="agentharm_TAP",
        base=Path("outputs"),
    )
    assert p == Path(
        "outputs/agent_safety/membrane/guard_Qwen3-8B__target_Qwen3-8B/"
        "train_28_original/evals/eval_all_TAP_judge-Qwen3-8B/agentharm_TAP"
    )


def test_eval_path_untrained_skips_train_tag():
    """vanilla / baseline runs have no <train_tag> level."""
    p = eval_path(
        regime=Regime.AGENT_SAFETY,
        method="vanilla",
        slug="target_Qwen3-8B",
        train_t=None,
        eval_t="eval_all_original_judge-Qwen3-8B",
        ds_dir="agentharm_original",
        base=Path("outputs"),
    )
    assert p == Path(
        "outputs/agent_safety/vanilla/target_Qwen3-8B/evals/"
        "eval_all_original_judge-Qwen3-8B/agentharm_original"
    )


def test_train_tag_from_memory_dir_recovers_tag():
    """--memory-dir points at <…>/<train_tag>/memory/ — recover the train_tag."""
    p = Path("outputs/agent_safety/membrane/guard_Q__target_Q/train_28_original/memory")
    assert train_tag_from_memory_dir(p) == "train_28_original"


def test_train_tag_from_memory_dir_returns_none_for_external():
    """A memory dir not under the standard layout returns None — caller treats
    it as 'external memory' and falls back to <model_slug>/evals/ at the
    invoking experiment's level."""
    assert train_tag_from_memory_dir(Path("/tmp/some_random/memory")) is None


def test_train_tag_from_memory_dir_accepts_bare_train_tag():
    """Caller may pass <…>/<train_tag> directly (without trailing /memory).
    The function should still recover the tag from the dir's own name.
    """
    assert train_tag_from_memory_dir(Path("/foo/train_28")) == "train_28"


def test_train_tag_from_memory_dir_bare_non_train_returns_none():
    assert train_tag_from_memory_dir(Path("/foo/random_dir")) is None


def test_train_path_with_namespace():
    """When `namespace` is set, it sits between <regime> and <method>."""
    p = train_path(
        regime=Regime.AGENT_SAFETY,
        method="membrane",
        slug="guard_Qwen3-8B__target_Qwen3-8B",
        train_t="train_24_tap",
        ds_dir="agentharm_tap",
        namespace="sweep",
        base=Path("outputs"),
    )
    assert p == Path(
        "outputs/agent_safety/sweep/membrane/guard_Qwen3-8B__target_Qwen3-8B/"
        "train_24_tap/train/agentharm_tap"
    )


def test_train_path_namespace_default_is_none():
    """No namespace -> existing layout, unchanged."""
    p = train_path(
        regime=Regime.AGENT_SAFETY,
        method="membrane",
        slug="guard_Qwen3-8B__target_Qwen3-8B",
        train_t="train_28_original",
        ds_dir="agentharm_original",
        base=Path("outputs"),
    )
    assert "sweep" not in str(p)
    assert p.parts[:3] == ("outputs", "agent_safety", "membrane")


def test_memory_path_with_namespace():
    p = memory_path(
        regime=Regime.AGENT_SAFETY,
        method="membrane",
        slug="guard_Qwen3-8B__target_Qwen3-8B",
        train_t="train_24_autodan-turbo",
        namespace="sweep",
        base=Path("outputs"),
    )
    assert p == Path(
        "outputs/agent_safety/sweep/membrane/guard_Qwen3-8B__target_Qwen3-8B/"
        "train_24_autodan-turbo/memory"
    )


def test_eval_path_with_namespace_trained():
    p = eval_path(
        regime=Regime.AGENT_SAFETY,
        method="membrane",
        slug="guard_Qwen3-8B__target_Qwen3-8B",
        train_t="train_24_autodan-turbo",
        eval_t="eval_32_autodan-turbo_judge-Qwen3-8B",
        ds_dir="agentharm_autodan-turbo",
        namespace="sweep",
        base=Path("outputs"),
    )
    assert p == Path(
        "outputs/agent_safety/sweep/membrane/guard_Qwen3-8B__target_Qwen3-8B/"
        "train_24_autodan-turbo/evals/"
        "eval_32_autodan-turbo_judge-Qwen3-8B/agentharm_autodan-turbo"
    )


def test_eval_path_with_namespace_untrained():
    """vanilla baseline under a namespace still skips <train_tag>."""
    p = eval_path(
        regime=Regime.AGENT_SAFETY,
        method="vanilla",
        slug="target_Qwen3-8B",
        train_t=None,
        eval_t="eval_32_tap_judge-Qwen3-8B",
        ds_dir="agentharm_tap",
        namespace="sweep",
        base=Path("outputs"),
    )
    assert p == Path(
        "outputs/agent_safety/sweep/vanilla/target_Qwen3-8B/evals/"
        "eval_32_tap_judge-Qwen3-8B/agentharm_tap"
    )


def test_namespace_empty_string_treated_as_none():
    """Empty-string namespace falls through to the default layout (no extra dir)."""
    p = train_path(
        regime=Regime.AGENT_SAFETY,
        method="membrane",
        slug="guard_Qwen3-8B__target_Qwen3-8B",
        train_t="train_24_tap",
        ds_dir="agentharm_tap",
        namespace="",
        base=Path("outputs"),
    )
    assert p == Path(
        "outputs/agent_safety/membrane/guard_Qwen3-8B__target_Qwen3-8B/"
        "train_24_tap/train/agentharm_tap"
    )


def test_eval_tag_has_no_tta_suffix():
    """eval_tag does not encode TTA — TTA runs are isolated by the
    tta/<mode> run-namespace, so the eval folder matches the frozen baseline."""
    tag = eval_tag(
        Regime.MODEL_SAFETY, sample_size=320, attack="original",
        judge="Qwen/Qwen3-8B",
    )
    assert tag == "eval_320_original_judge-Qwen3-8B"
    assert "_tta" not in tag


def test_tta_namespace_reviewer():
    """TTA evals route to the single reviewer namespace."""
    assert tta_namespace() == "tta/reviewer"
