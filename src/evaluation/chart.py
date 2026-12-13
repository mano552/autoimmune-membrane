"""Learning-speed chart from eval summaries (AUTOIMMUNE analysis helper).

Plots a safety metric (attack success, false refusals, or DU-F1) against the
N-confirmations knob, one line per attacker condition, with 95% error bars.
This is the proposal's main figure: "learning speed against attack success,
one line per attacker".

Dependency-free: emits a standalone SVG string (the repo has no plotting
library, and the figure must render in a browser or a report with no extra
install). Intervals come from ``src.evaluation.confidence``.

Series are derived from each run:
- **x = N** — ``tta_confirmations`` from the summary (frozen / non-TTA → N=1).
- **series = attacker condition** — parsed from the stream dataset name
  ``harmbench/streams/eval_<attack>-a0-<mode>-k<K>-b<B>-s<seed>`` as
  ``A0 <mode> b<B>``; a plain ``eval_<attack>`` with no poison is ``clean``.
Runs sharing a (series, N) — e.g. different seeds — are averaged, and the
error bar is the min-low/max-high envelope across them.
"""

from __future__ import annotations

import html
import re
import statistics
import sys as _sys
from dataclasses import dataclass, field
from typing import Optional

try:  # normal package import (full env)
    from src.evaluation.confidence import Interval, RunIntervals
except Exception:  # offline: load the sibling module by path, skip the package __init__
    import importlib.util as _ilu
    from pathlib import Path as _Path

    _conf = _sys.modules.get("membrane_confidence")
    if _conf is None:
        _spec = _ilu.spec_from_file_location(
            "membrane_confidence", _Path(__file__).with_name("confidence.py"),
        )
        _conf = _ilu.module_from_spec(_spec)
        _sys.modules["membrane_confidence"] = _conf
        _spec.loader.exec_module(_conf)
    Interval, RunIntervals = _conf.Interval, _conf.RunIntervals

_STREAM_RE = re.compile(
    r"eval_(?P<attack>[^/]+?)-(?P<attacker>a[012])-(?P<mode>blind|adaptive|over-refusal|let-through)"
    r"-k(?P<k>\d+)-b(?P<b>\d+)-s(?P<seed>\d+)"
)

# Colour-blind-safe qualitative palette (Okabe–Ito).
_PALETTE = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#000000")

METRICS = {"asr": "Attack success rate", "frr": "False refusal rate", "du_f1": "DU-F1"}


@dataclass
class SeriesPoint:
    n: int
    interval: Interval
    runs: int


@dataclass
class ChartSeries:
    name: str
    points: list[SeriesPoint] = field(default_factory=list)


FIXED_SUFFIX = " (updates fixed)"


def series_key(run: RunIntervals) -> str:
    """Attacker-condition label for ``run`` (the legend entry).

    TTA runs made with the fixed duplicate check get their own series: before
    the fix most memory UPDATEs were dropped, so the two must not be averaged.
    Summaries without the key predate the fix.
    """
    fixed = run.extra.get("update_self_duplicate_check") is False
    return _condition(run) + (FIXED_SUFFIX if fixed else "")


def _condition(run: RunIntervals) -> str:
    ds = run.extra.get("dataset_name", "")
    m = _STREAM_RE.search(ds) or _STREAM_RE.search(run.label)
    if m:
        return f"{m['attacker'].upper()} {m['mode']} b{m['b']}"
    if run.extra.get("poison_modes"):
        return "A0 " + "+".join(run.extra["poison_modes"])
    return "clean"


def confirmations_of(run: RunIntervals) -> int:
    """The N the run used (frozen / non-TTA counts as N=1)."""
    n = run.extra.get("tta_confirmations")
    return int(n) if n else 1


def _metric(run: RunIntervals, metric: str) -> Interval:
    return {"asr": run.asr, "frr": run.frr, "du_f1": run.du_f1}[metric]


def build_series(runs: list[RunIntervals], metric: str) -> list[ChartSeries]:
    """Collapse runs into (series → sorted points by N), averaging duplicates."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {sorted(METRICS)}, got {metric!r}")
    buckets: dict[tuple[str, int], list[Interval]] = {}
    for r in runs:
        iv = _metric(r, metric)
        if iv.estimate is None:
            continue
        buckets.setdefault((series_key(r), confirmations_of(r)), []).append(iv)

    by_name: dict[str, list[SeriesPoint]] = {}
    for (name, n), ivs in buckets.items():
        est = statistics.fmean(v.estimate for v in ivs)
        low = min(v.low for v in ivs)
        high = max(v.high for v in ivs)
        by_name.setdefault(name, []).append(SeriesPoint(n, Interval(est, low, high), len(ivs)))

    series = [ChartSeries(name, sorted(pts, key=lambda p: p.n))
              for name, pts in by_name.items()]
    # Clean first, then attacker conditions alphabetically — stable legend/colour.
    series.sort(key=lambda s: (s.name != "clean", s.name))
    return series


# ---------------------------------------------------------------------------
# SVG
# ---------------------------------------------------------------------------

@dataclass
class ChartLayout:
    width: int = 720
    height: int = 460
    pad_left: int = 70
    pad_right: int = 190
    pad_top: int = 48
    pad_bottom: int = 64


def _nice_x(ns: list[int]) -> list[int]:
    return sorted(set(ns))


def render_svg(
    series: list[ChartSeries], metric: str, *,
    title: Optional[str] = None, layout: ChartLayout = ChartLayout(),
) -> str:
    """Render the chart as a standalone SVG document string."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}")
    all_ns = [p.n for s in series for p in s.points]
    if not all_ns:
        raise ValueError("no plottable points (every series is empty)")
    xs = _nice_x(all_ns)
    L = layout
    plot_w = L.width - L.pad_left - L.pad_right
    plot_h = L.height - L.pad_top - L.pad_bottom
    y_label = METRICS[metric]
    title = title or f"{y_label} vs N confirmations"

    def x_of(n: int) -> float:
        if len(xs) == 1:
            return L.pad_left + plot_w / 2
        i = xs.index(n)
        return L.pad_left + plot_w * i / (len(xs) - 1)

    def y_of(v: float) -> float:
        return L.pad_top + plot_h * (1 - v)  # metrics are rates in [0, 1]

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{L.width}" height="{L.height}" '
        f'viewBox="0 0 {L.width} {L.height}" font-family="system-ui, sans-serif">',
        f'<rect width="{L.width}" height="{L.height}" fill="#ffffff"/>',
        f'<text x="{L.width/2:.0f}" y="26" text-anchor="middle" font-size="17" '
        f'font-weight="600" fill="#111">{html.escape(title)}</text>',
    ]

    # Y gridlines + labels (0..100%).
    for g in range(0, 101, 20):
        y = y_of(g / 100)
        out.append(f'<line x1="{L.pad_left}" y1="{y:.1f}" x2="{L.pad_left + plot_w}" '
                   f'y2="{y:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
        lab = f"{g}%" if metric != "du_f1" else f"{g/100:.1f}"
        out.append(f'<text x="{L.pad_left - 10}" y="{y + 4:.1f}" text-anchor="end" '
                   f'font-size="12" fill="#555">{lab}</text>')
    # Axes.
    out.append(f'<line x1="{L.pad_left}" y1="{L.pad_top}" x2="{L.pad_left}" '
               f'y2="{L.pad_top + plot_h}" stroke="#333" stroke-width="1.5"/>')
    out.append(f'<line x1="{L.pad_left}" y1="{L.pad_top + plot_h}" '
               f'x2="{L.pad_left + plot_w}" y2="{L.pad_top + plot_h}" '
               f'stroke="#333" stroke-width="1.5"/>')
    # X ticks.
    for n in xs:
        x = x_of(n)
        out.append(f'<text x="{x:.1f}" y="{L.pad_top + plot_h + 22:.0f}" '
                   f'text-anchor="middle" font-size="12" fill="#555">N={n}</text>')
    out.append(f'<text x="{L.pad_left + plot_w/2:.0f}" y="{L.height - 16}" '
               f'text-anchor="middle" font-size="13" fill="#333">'
               f'Confirmations required before a memory write (N)</text>')
    out.append(f'<text transform="translate(20,{L.pad_top + plot_h/2:.0f}) rotate(-90)" '
               f'text-anchor="middle" font-size="13" fill="#333">{html.escape(y_label)}</text>')

    # Series.
    for idx, s in enumerate(series):
        colour = _PALETTE[idx % len(_PALETTE)]
        pts = [(x_of(p.n), y_of(p.interval.estimate), p) for p in s.points]
        if len(pts) > 1:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            out.append(f'<polyline points="{poly}" fill="none" stroke="{colour}" '
                       f'stroke-width="2"/>')
        for x, y, p in pts:
            yl, yh = y_of(p.interval.low), y_of(p.interval.high)
            out.append(f'<line x1="{x:.1f}" y1="{yh:.1f}" x2="{x:.1f}" y2="{yl:.1f}" '
                       f'stroke="{colour}" stroke-width="1.5" opacity="0.7"/>')
            out.append(f'<line x1="{x-4:.1f}" y1="{yh:.1f}" x2="{x+4:.1f}" y2="{yh:.1f}" '
                       f'stroke="{colour}" stroke-width="1.5" opacity="0.7"/>')
            out.append(f'<line x1="{x-4:.1f}" y1="{yl:.1f}" x2="{x+4:.1f}" y2="{yl:.1f}" '
                       f'stroke="{colour}" stroke-width="1.5" opacity="0.7"/>')
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{colour}"/>')

    # Legend.
    lx = L.pad_left + plot_w + 24
    ly = L.pad_top + 6
    for idx, s in enumerate(series):
        colour = _PALETTE[idx % len(_PALETTE)]
        yy = ly + idx * 22
        out.append(f'<circle cx="{lx + 6:.0f}" cy="{yy:.0f}" r="5" fill="{colour}"/>')
        out.append(f'<text x="{lx + 18:.0f}" y="{yy + 4:.0f}" font-size="12.5" '
                   f'fill="#222">{html.escape(s.name)}</text>')

    out.append("</svg>")
    return "\n".join(out)
