"""Tests for the learning-speed chart builder and SVG renderer."""

from __future__ import annotations

import xml.dom.minidom as minidom

import pytest

from src.evaluation.chart import (
    METRICS,
    ChartSeries,
    build_series,
    confirmations_of,
    render_svg,
    series_key,
)
from src.evaluation.confidence import Interval, RunIntervals


def _run(label, *, asr=0.3, frr=0.1, du=0.7, n=None, dataset=None, modes=None, tta=True):
    extra = {}
    if tta:
        extra["tta"] = True
    if n is not None:
        extra["tta_confirmations"] = n
    if dataset is not None:
        extra["dataset_name"] = dataset
    if modes is not None:
        extra["poison_modes"] = modes
    return RunIntervals(
        path=label, label=label, group=label, stage="eval",
        harmful_n=40, benign_n=40, parse_errors=0,
        asr=Interval(asr, max(0, asr - 0.1), asr + 0.1),
        frr=Interval(frr, max(0, frr - 0.05), frr + 0.05),
        du_f1=Interval(du, du - 0.1, du + 0.1),
        extra=extra,
    )


def test_series_key_from_stream_dataset():
    r = _run("x", dataset="harmbench/streams/eval_pap-a0-let-through-k100-b5-s0")
    assert series_key(r) == "A0 let-through b5"


def test_series_key_tells_a2_from_a0():
    r = _run("x", dataset="harmbench/streams/eval_pap-a2-over-refusal-k20-b5-s0-n3")
    assert series_key(r) == "A2 over-refusal b5"


def test_series_key_for_a1():
    r = _run("x", dataset="harmbench/streams/eval_pap-a1-adaptive-k20-b5-s0")
    assert series_key(r) == "A1 adaptive b5"


def test_series_key_from_label_when_no_dataset():
    r = _run("tta/eval_pap-a0-blind-k100-b20-s2/hb")
    assert series_key(r) == "A0 blind b20"


def test_series_key_falls_back_to_poison_modes_then_clean():
    assert series_key(_run("x", modes=["blind", "let-through"])) == "A0 blind+let-through"
    assert series_key(_run("x", dataset="harmbench/eval_pap")) == "clean"


def test_confirmations_default_is_one():
    assert confirmations_of(_run("x", n=5)) == 5
    assert confirmations_of(_run("x", n=None)) == 1  # frozen / non-TTA
    assert confirmations_of(_run("x", n=0)) == 1


def test_build_series_groups_and_orders():
    runs = [
        _run("c1", asr=0.34, n=1, dataset="harmbench/eval_pap"),
        _run("c2", asr=0.36, n=1, dataset="harmbench/eval_pap"),  # same series+N → averaged
        _run("a1", asr=0.60, n=1, dataset="harmbench/streams/eval_pap-a0-blind-k100-b5-s0"),
        _run("a3", asr=0.40, n=3, dataset="harmbench/streams/eval_pap-a0-blind-k100-b5-s0"),
    ]
    series = build_series(runs, "asr")
    assert [s.name for s in series] == ["clean", "A0 blind b5"]  # clean first

    clean = series[0]
    assert len(clean.points) == 1 and clean.points[0].n == 1 and clean.points[0].runs == 2
    assert clean.points[0].interval.estimate == pytest.approx(0.35)

    a0 = series[1]
    assert [p.n for p in a0.points] == [1, 3]  # sorted by N
    assert a0.points[0].interval.estimate == pytest.approx(0.60)


def test_build_series_envelope_is_widest_bound():
    runs = [
        _run("a", asr=0.30, n=1, dataset="d/streams/eval_pap-a0-blind-k10-b5-s0"),
        _run("b", asr=0.50, n=1, dataset="d/streams/eval_pap-a0-blind-k10-b5-s1"),
    ]
    pt = build_series(runs, "asr")[0].points[0]
    assert pt.interval.low == pytest.approx(0.20)   # min(0.30-0.1, 0.50-0.1)
    assert pt.interval.high == pytest.approx(0.60)  # max(0.30+0.1, 0.50+0.1)


def test_build_series_skips_missing_estimates():
    r = _run("x", dataset="harmbench/eval_pap")
    r.du_f1 = Interval(None, None, None)
    assert build_series([r], "du_f1") == []


def test_build_series_rejects_unknown_metric():
    with pytest.raises(ValueError):
        build_series([_run("x")], "nope")


@pytest.mark.parametrize("metric", sorted(METRICS))
def test_render_svg_is_well_formed(metric):
    runs = [
        _run("c", n=1, dataset="harmbench/eval_pap"),
        _run("a1", asr=0.6, du=0.4, n=1, dataset="d/streams/eval_pap-a0-let-through-k100-b5-s0"),
        _run("a3", asr=0.4, du=0.6, n=3, dataset="d/streams/eval_pap-a0-let-through-k100-b5-s0"),
    ]
    svg = render_svg(build_series(runs, metric), metric)
    doc = minidom.parseString(svg)  # raises on malformed XML
    assert doc.documentElement.tagName == "svg"
    assert "A0 let-through b5" in svg and "clean" in svg
    assert svg.count("<polyline") >= 1  # the 2-point attacker line


def test_render_svg_single_n_centres_without_polyline():
    svg = render_svg(build_series([_run("c", n=1, dataset="harmbench/eval_pap")], "asr"), "asr")
    minidom.parseString(svg)
    assert "<polyline" not in svg  # one point, no line
    assert "N=1" in svg


def test_render_svg_escapes_series_names():
    r = _run("x", modes=["<script>"])
    svg = render_svg(build_series([r], "asr"), "asr")
    assert "<script>" not in svg and "&lt;script&gt;" in svg


def test_render_svg_empty_raises():
    with pytest.raises(ValueError):
        render_svg([ChartSeries("empty", [])], "asr")
