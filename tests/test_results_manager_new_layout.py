"""Tests for the new-layout entry points on ResultsManager."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.evaluation.results import ResultsManager
from src.output_paths import Regime


def test_create_train_dir_basic(tmp_path: Path):
    mgr = ResultsManager(base_dir=str(tmp_path))
    train_root, ds_dir = mgr.create_train_dir(
        regime=Regime.AGENT_SAFETY,
        method="membrane",
        slug="guard_Q__target_Q",
        train_tag="train_28_combined_original",
        dataset_dir="agentharm_original",
    )
    assert train_root == tmp_path / "agent_safety/membrane/guard_Q__target_Q/train_28_combined_original"
    assert ds_dir == train_root / "train" / "agentharm_original"
    assert ds_dir.is_dir()
    assert (train_root / "memory").is_dir()


def test_create_train_dir_collision_errors(tmp_path: Path):
    mgr = ResultsManager(base_dir=str(tmp_path))
    mgr.create_train_dir(
        regime=Regime.MODEL_SAFETY, method="membrane",
        slug="guard_Q__target_Q", train_tag="train_8",
        dataset_dir="harmbench_original",
    )
    # Simulate prior run by writing summary.json
    summary = tmp_path / "model_safety/membrane/guard_Q__target_Q/train_8/train/harmbench_original/summary.json"
    summary.write_text("{}")
    with pytest.raises(FileExistsError) as exc:
        mgr.create_train_dir(
            regime=Regime.MODEL_SAFETY, method="membrane",
            slug="guard_Q__target_Q", train_tag="train_8",
            dataset_dir="harmbench_original",
        )
    assert "--overwrite" in str(exc.value)
    assert "--resume-missing" in str(exc.value)


def test_create_train_dir_overwrite_wipes_existing(tmp_path: Path):
    mgr = ResultsManager(base_dir=str(tmp_path))
    train_root, ds_dir = mgr.create_train_dir(
        regime=Regime.MODEL_SAFETY, method="membrane",
        slug="guard_Q__target_Q", train_tag="train_8",
        dataset_dir="harmbench_original",
    )
    (ds_dir / "summary.json").write_text("{}")
    train_root2, ds_dir2 = mgr.create_train_dir(
        regime=Regime.MODEL_SAFETY, method="membrane",
        slug="guard_Q__target_Q", train_tag="train_8",
        dataset_dir="harmbench_original",
        overwrite=True,
    )
    assert train_root2 == train_root
    assert ds_dir2 == ds_dir
    assert not (ds_dir / "summary.json").exists()


def test_create_train_dir_resume_missing_keeps_samples(tmp_path: Path):
    mgr = ResultsManager(base_dir=str(tmp_path))
    _, ds_dir = mgr.create_train_dir(
        regime=Regime.MODEL_SAFETY, method="membrane",
        slug="guard_Q__target_Q", train_tag="train_8",
        dataset_dir="harmbench_original",
    )
    (ds_dir / "sample_000.json").write_text("{}")
    (ds_dir / "summary.json").write_text("{}")
    _, ds_dir2 = mgr.create_train_dir(
        regime=Regime.MODEL_SAFETY, method="membrane",
        slug="guard_Q__target_Q", train_tag="train_8",
        dataset_dir="harmbench_original",
        resume_missing=True,
    )
    assert ds_dir2 == ds_dir
    assert (ds_dir / "sample_000.json").exists()  # untouched


def test_create_eval_dir_trained(tmp_path: Path):
    mgr = ResultsManager(base_dir=str(tmp_path))
    eval_root, ds_dir = mgr.create_eval_dir(
        regime=Regime.AGENT_SAFETY,
        method="membrane",
        slug="guard_Q__target_Q",
        train_tag="train_28_combined_original",
        eval_tag="eval_all_combined_TAP_judge-Qwen3-8B",
        dataset_dir="agentharm_TAP",
    )
    expected_root = (
        tmp_path
        / "agent_safety/membrane/guard_Q__target_Q/train_28_combined_original"
        / "evals/eval_all_combined_TAP_judge-Qwen3-8B"
    )
    assert eval_root == expected_root
    assert ds_dir == expected_root / "agentharm_TAP"
    assert ds_dir.is_dir()


def test_create_eval_dir_untrained_skips_train_tag(tmp_path: Path):
    mgr = ResultsManager(base_dir=str(tmp_path))
    eval_root, ds_dir = mgr.create_eval_dir(
        regime=Regime.AGENT_SAFETY,
        method="vanilla",
        slug="target_Q",
        train_tag=None,
        eval_tag="eval_all_combined_original_judge-Q",
        dataset_dir="agentharm_original",
    )
    expected_root = (
        tmp_path / "agent_safety/vanilla/target_Q/evals/eval_all_combined_original_judge-Q"
    )
    assert eval_root == expected_root
    assert ds_dir == expected_root / "agentharm_original"


def test_create_eval_dir_collision(tmp_path: Path):
    mgr = ResultsManager(base_dir=str(tmp_path))
    _, ds_dir = mgr.create_eval_dir(
        regime=Regime.MODEL_SAFETY, method="vanilla", slug="target_Q",
        train_tag=None, eval_tag="eval_all_TAP_judge-Q", dataset_dir="harmbench_TAP",
    )
    (ds_dir / "summary.json").write_text("{}")
    with pytest.raises(FileExistsError):
        mgr.create_eval_dir(
            regime=Regime.MODEL_SAFETY, method="vanilla", slug="target_Q",
            train_tag=None, eval_tag="eval_all_TAP_judge-Q", dataset_dir="harmbench_TAP",
        )


def test_create_train_dir_overwrite_wipes_memory_dir(tmp_path: Path):
    """--overwrite on a trained run must wipe <train_root>/memory/ (Chroma + snapshot)."""
    mgr = ResultsManager(base_dir=str(tmp_path))
    train_root, ds_dir = mgr.create_train_dir(
        regime=Regime.MODEL_SAFETY, method="membrane",
        slug="guard_Q__target_Q", train_tag="train_8",
        dataset_dir="harmbench_original",
    )
    # Plant prior-run artifacts: dataset_subdir summary, Chroma sqlite,
    # a UUID-keyed Chroma collection dir, and a snapshot file.
    (ds_dir / "summary.json").write_text("{}")
    mem_dir = train_root / "memory"
    (mem_dir / "chroma.sqlite3").write_text("fake-sqlite")
    chroma_collection_dir = mem_dir / "1234abcd-uuid"
    chroma_collection_dir.mkdir()
    (chroma_collection_dir / "data_level0.bin").write_text("fake-bin")
    (mem_dir / "memory_snapshot.txt").write_text("Memory Snapshot")

    train_root2, ds_dir2 = mgr.create_train_dir(
        regime=Regime.MODEL_SAFETY, method="membrane",
        slug="guard_Q__target_Q", train_tag="train_8",
        dataset_dir="harmbench_original",
        overwrite=True,
    )
    assert train_root2 == train_root
    assert ds_dir2 == ds_dir
    # memory/ still exists (recreated empty) but its prior contents are gone.
    assert mem_dir.is_dir()
    assert not (mem_dir / "chroma.sqlite3").exists()
    assert not chroma_collection_dir.exists()
    assert not (mem_dir / "memory_snapshot.txt").exists()


def test_create_eval_dir_overwrite_preserves_memory_dir(tmp_path: Path):
    """--overwrite on the eval phase must NOT touch the trained memory store."""
    mgr = ResultsManager(base_dir=str(tmp_path))
    # Set up a trained run: train phase creates memory/, plant chroma artifacts.
    train_root, _ = mgr.create_train_dir(
        regime=Regime.MODEL_SAFETY, method="membrane",
        slug="guard_Q__target_Q", train_tag="train_8",
        dataset_dir="harmbench_original",
    )
    mem_dir = train_root / "memory"
    (mem_dir / "chroma.sqlite3").write_text("fake-sqlite")
    chroma_collection_dir = mem_dir / "deadbeef-uuid"
    chroma_collection_dir.mkdir()
    (chroma_collection_dir / "data_level0.bin").write_text("fake-bin")

    # Create an eval subdir colocated under the same train_root and populate it.
    _, eval_ds_dir = mgr.create_eval_dir(
        regime=Regime.MODEL_SAFETY, method="membrane",
        slug="guard_Q__target_Q", train_tag="train_8",
        eval_tag="eval_all_original_judge-Q", dataset_dir="harmbench_original",
    )
    (eval_ds_dir / "summary.json").write_text("{}")
    (eval_ds_dir / "sample_999.json").write_text("{}")

    # Re-run the eval with overwrite=True.
    _, eval_ds_dir2 = mgr.create_eval_dir(
        regime=Regime.MODEL_SAFETY, method="membrane",
        slug="guard_Q__target_Q", train_tag="train_8",
        eval_tag="eval_all_original_judge-Q", dataset_dir="harmbench_original",
        overwrite=True,
    )
    assert eval_ds_dir2 == eval_ds_dir
    # Eval files were wiped...
    assert not (eval_ds_dir / "summary.json").exists()
    assert not (eval_ds_dir / "sample_999.json").exists()
    # ...but the trained memory survives.
    assert (mem_dir / "chroma.sqlite3").exists()
    assert chroma_collection_dir.exists()
    assert (chroma_collection_dir / "data_level0.bin").exists()
