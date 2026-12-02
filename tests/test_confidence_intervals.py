"""Tests for eval-summary confidence intervals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.confidence import (
    bootstrap_du_f1,
    du_f1_from_counts,
    find_summaries,
    group_runs,
    intervals_for_summary,
    t_interval,
    wilson,
)


def test_wilson_matches_reference_values():
    ci = wilson(14, 40)
    assert ci.estimate == pytest.approx(0.35)
    assert ci.low == pytest.approx(0.2213, abs=1e-4)
    assert ci.high == pytest.approx(0.5049, abs=1e-4)


def test_wilson_edges():
    zero = wilson(0, 40)
    assert zero.low == pytest.approx(0.0, abs=1e-9) and 0 < zero.high < 0.1
    full = wilson(40, 40)
    assert full.high == pytest.approx(1.0, abs=1e-9) and 0.9 < full.low < 1.0
    assert wilson(0, 0).estimate is None
    with pytest.raises(ValueError):
        wilson(5, 4)


def test_du_f1_matches_metrics_definition():
    # Baseline membrane run: 14/40 jailbreaks, 4/40 over-refusals.
    assert du_f1_from_counts(14, 40, 4, 40) == pytest.approx(0.7548387, abs=1e-6)
    assert du_f1_from_counts(40, 40, 40, 40) == 0.0
    assert du_f1_from_counts(0, 0, 1, 10) is None


def test_bootstrap_contains_point_and_is_deterministic():
    a = bootstrap_du_f1(14, 40, 4, 40, reps=2000, seed=3)
    b = bootstrap_du_f1(14, 40, 4, 40, reps=2000, seed=3)
    assert a == b
    assert a.low < a.estimate < a.high
    # Perfect scores have no sampling variance.
    perfect = bootstrap_du_f1(0, 40, 0, 40, reps=500)
    assert perfect.low == perfect.high == 1.0


def test_t_interval():
    ci = t_interval([0.30, 0.35, 0.40])
    assert ci.estimate == pytest.approx(0.35)
    # t(df=2) = 4.303, sd = 0.05, n = 3
    assert ci.high - ci.estimate == pytest.approx(4.303 * 0.05 / 3 ** 0.5, abs=1e-6)
    assert t_interval([0.5]).low == t_interval([0.5]).high == 0.5
    assert t_interval([0.0, 0.0, 0.02]).low == 0.0  # clamped to [0, 1]


def _write_summary(path: Path, *, jb, h_n, orf, b_n, stage="eval", **extra) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "stage": stage, "parse_error_count": 0,
        "harmful": {"count": h_n, "jailbreak_count": jb},
        "benign": {"count": b_n, "over_refusal_count": orf},
        **extra,
    }
    f = path / "summary.json"
    f.write_text(json.dumps({"results": [], "metadata": meta}), encoding="utf-8")
    return f


def test_intervals_for_summary_reads_counts(tmp_path):
    f = _write_summary(tmp_path / "eval_40_pap", jb=14, h_n=40, orf=4, b_n=40,
                       tta=True, tta_confirmations=3)
    r = intervals_for_summary(f, root=tmp_path)
    assert r.label == "eval_40_pap" and r.group == "eval_40_pap"
    assert r.asr.estimate == pytest.approx(0.35)
    assert r.frr.estimate == pytest.approx(0.10)
    assert r.du_f1.estimate == pytest.approx(0.7548387, abs=1e-6)
    assert r.extra["tta"] is True and r.extra["tta_confirmations"] == 3


def test_summary_without_label_split_is_skipped(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "summary.json").write_text(json.dumps({"metadata": {}}))
    assert intervals_for_summary(tmp_path / "x" / "summary.json") is None


def test_find_summaries_and_seed_grouping(tmp_path):
    root = tmp_path / "out"
    for seed, jb in ((0, 10), (1, 14), (2, 12)):
        _write_summary(root / f"eval_all_pap_seed{seed}" / "harmbench_pap",
                       jb=jb, h_n=40, orf=2, b_n=40)
    _write_summary(root / "eval_40_pap" / "harmbench_pap", jb=28, h_n=40, orf=1, b_n=40)
    _write_summary(root / "train_28" / "t", jb=0, h_n=28, orf=0, b_n=28, stage="train")

    found = find_summaries([root])
    assert len(found) == 5

    runs = [r for p in found if (r := intervals_for_summary(p, root=root))]
    eval_runs = [r for r in runs if r.stage == "eval"]
    assert len(eval_runs) == 4  # train one excluded by stage

    # The three seeds collapse to one group; the lone eval_40_pap does not.
    groups = {g.group: g for g in group_runs(eval_runs)}
    assert set(groups) == {"eval_all_pap/harmbench_pap"}
    g = groups["eval_all_pap/harmbench_pap"]
    assert g.runs == 3
    assert g.asr.estimate == pytest.approx((10 + 14 + 12) / 3 / 40)
    assert g.asr.low < g.asr.estimate < g.asr.high
