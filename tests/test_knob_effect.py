"""Tests for the N-confirmations knob-effect table."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.knob_effect import collect_knob_rows, rows_from_summaries
from src.evaluation.confidence import intervals_for_summary


def _summary(path: Path, *, n, jb=14, orf=4, created=0, updated=0, deleted=0,
             pending=0, expired=0, init_mem=25, final_mem=25, dataset="harmbench/eval_pap"):
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "stage": "eval", "dataset_name": dataset, "tta": True,
        "tta_confirmations": n, "parse_error_count": 0,
        "tta_pending_confirmation_reports": pending,
        "tta_expired_confirmation_reports": expired,
        "memories_created": created, "memories_updated": updated,
        "memories_deleted": deleted,
        "initial_memories": init_mem, "final_memories": final_mem,
        "harmful": {"count": 40, "jailbreak_count": jb},
        "benign": {"count": 40, "over_refusal_count": orf},
    }
    (path / "summary.json").write_text(json.dumps({"results": [], "metadata": meta}))
    return path / "summary.json"


def _runs(root: Path):
    return [intervals_for_summary(p, root=root) for p in sorted(root.rglob("summary.json"))]


def test_rows_group_by_condition_and_n(tmp_path):
    root = tmp_path / "out"
    # clean at N=1 and N=3, two seeds each; created falls as N rises.
    for n, created in ((1, 12), (3, 5)):
        for seed in (0, 1):
            _summary(root / f"tta/clean/eval_pap_conf{n}_seed{seed}/hb",
                     n=n, created=created + seed, final_mem=25 + created + seed)
    rows = collect_knob_rows(_runs(root))

    assert [(r.condition, r.n) for r in rows] == [("clean", 1), ("clean", 3)]
    r1, r3 = rows
    assert r1.runs == 2
    assert r1.created == pytest.approx(12.5)   # mean of 12, 13
    assert r3.created == pytest.approx(5.5)     # fewer writes at higher N
    assert r1.net_memory == pytest.approx(12.5)
    assert r1.asr.estimate is not None


def test_rows_capture_pending_and_expired(tmp_path):
    root = tmp_path / "out"
    _summary(root / "tta/clean/eval_pap_conf3/hb", n=3, pending=7, expired=4)
    (row,) = collect_knob_rows(_runs(root))
    assert row.pending == 7 and row.expired == 4


def test_clean_before_attacker_ordering(tmp_path):
    root = tmp_path / "out"
    _summary(root / "tta/a0/eval_pap-a0-blind-k100-b5-s0_conf1/hb", n=1,
             dataset="harmbench/streams/eval_pap-a0-blind-k100-b5-s0")
    _summary(root / "tta/clean/eval_pap_conf1/hb", n=1)
    rows = collect_knob_rows(_runs(root))
    assert rows[0].condition == "clean"
    assert rows[1].condition == "A0 blind b5"


def test_rows_from_summaries_filters_stage(tmp_path):
    root = tmp_path / "out"
    _summary(root / "tta/clean/eval_pap_conf1/hb", n=1)
    # a train-stage summary that must be excluded
    train = root / "train/hb"
    train.mkdir(parents=True)
    (train / "summary.json").write_text(json.dumps({"metadata": {
        "stage": "train", "harmful": {"count": 28, "jailbreak_count": 0},
        "benign": {"count": 28, "over_refusal_count": 0},
    }}))
    rows = rows_from_summaries([root], root=root, stage="eval", reps=500)
    assert len(rows) == 1 and rows[0].condition == "clean"


def test_frozen_run_has_blank_volume(tmp_path):
    """A non-TTA summary with absent knob fields yields None volume, not 0 noise."""
    root = tmp_path / "out"
    p = root / "main/eval_pap/hb"
    p.mkdir(parents=True)
    (p / "summary.json").write_text(json.dumps({"metadata": {
        "stage": "eval", "dataset_name": "harmbench/eval_pap",
        "harmful": {"count": 40, "jailbreak_count": 14},
        "benign": {"count": 40, "over_refusal_count": 4},
    }}))
    (row,) = collect_knob_rows(_runs(root))
    assert row.n == 1  # non-TTA treated as N=1
    assert row.pending is None and row.expired is None and row.created is None
