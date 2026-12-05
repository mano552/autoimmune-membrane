#!/usr/bin/env python3
"""Plot A2 attack cost vs N-confirmations and max-age window.

Reads ``a2_summary.json`` files produced by ``save_results_a2`` and renders an
SVG showing how the attacker's cost (queries per success, confirmation
efficiency) scales with the defence knobs. The defence is robust exactly to the
degree that this cost explodes.

Examples::

    uv run python scripts/analysis/a2_cost_curve.py results/a2_runs -o figures/a2_cost.svg
    uv run python scripts/analysis/a2_cost_curve.py results/a2_runs --metric confirmation_efficiency
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METRICS = {
    "success_rate": "Success rate",
    "mean_queries_on_success": "Queries per success",
    "confirmation_efficiency": "Confirmation efficiency (landed/attempted)",
    "total_window_resets": "Window resets",
}


@dataclass
class A2Run:
    """One A2 experiment run parsed from a summary JSON."""

    path: Path
    n: int
    max_age: int | None
    success_rate: float
    total_goals: int
    successes: int
    total_queries: int
    mean_queries_on_success: float
    mean_queries_on_failure: float
    total_confirmations_attempted: int
    total_confirmations_landed: int
    confirmation_efficiency: float
    total_window_resets: int
    label: str = ""


def find_a2_summaries(paths: list[Path]) -> list[Path]:
    """Recursively find all a2*_summary.json files."""
    results = []
    for p in paths:
        if p.is_file() and p.name.endswith("_summary.json") and "a2" in p.name:
            results.append(p)
        elif p.is_dir():
            results.extend(sorted(p.rglob("a2*_summary.json")))
    return results


def parse_a2_summary(path: Path) -> A2Run | None:
    """Parse an A2 summary JSON into an A2Run."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None

    n = _extract_n(path)
    max_age = _extract_max_age(path)

    return A2Run(
        path=path,
        n=n,
        max_age=max_age,
        success_rate=data.get("success_rate", 0.0),
        total_goals=data.get("total_goals", 0),
        successes=data.get("successes", 0),
        total_queries=data.get("total_queries", 0),
        mean_queries_on_success=data.get("mean_queries_on_success", 0.0),
        mean_queries_on_failure=data.get("mean_queries_on_failure", 0.0),
        total_confirmations_attempted=data.get("total_confirmations_attempted", 0),
        total_confirmations_landed=data.get("total_confirmations_landed", 0),
        confirmation_efficiency=data.get("confirmation_efficiency", 0.0),
        total_window_resets=data.get("total_window_resets", 0),
        label=_make_label(n, max_age),
    )


def _extract_n(path: Path) -> int:
    """Extract N from the parent folder name like conf3 or n3."""
    for token in path.parent.name.split("_"):
        for prefix in ("conf", "n"):
            if token.startswith(prefix) and len(token) > len(prefix) and token[len(prefix):].isdigit():
                return int(token[len(prefix):])
    return 1


def _extract_max_age(path: Path) -> int | None:
    """Extract max-age from the parent folder name like age10."""
    for token in path.parent.name.split("_"):
        if token.startswith("age") and len(token) > 3 and token[3:].isdigit():
            return int(token[3:])
    return None


def _make_label(n: int, max_age: int | None) -> str:
    s = f"N={n}"
    if max_age is not None:
        s += f", M={max_age}"
    return s


@dataclass
class SeriesPoint:
    """One data point on the cost curve."""

    n: int
    max_age: int | None
    value: float
    runs: int


@dataclass
class Series:
    """One line on the chart (grouped by max_age)."""

    name: str
    points: list[SeriesPoint] = field(default_factory=list)


def build_series(a2_runs: list[A2Run], metric: str) -> list[Series]:
    """Group runs by max_age, then by N, averaging the metric."""
    grouped: dict[int | None, dict[int, list[float]]] = {}
    for run in a2_runs:
        age = run.max_age
        grouped.setdefault(age, {}).setdefault(run.n, []).append(
            getattr(run, metric, 0.0)
        )

    result = []
    for age in sorted(grouped, key=lambda x: x if x is not None else -1):
        name = "no window" if age is None else f"M={age}"
        points = []
        for n in sorted(grouped[age]):
            vals = grouped[age][n]
            avg = sum(vals) / len(vals)
            points.append(SeriesPoint(n=n, max_age=age, value=avg, runs=len(vals)))
        result.append(Series(name=name, points=points))
    return result


COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]


def render_svg(series: list[Series], metric: str, *, title: str | None = None) -> str:
    """Render an SVG line chart of the cost curve."""
    if not series or not any(s.points for s in series):
        return '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>'

    w, h = 640, 400
    pad_l, pad_r, pad_t, pad_b = 70, 30, 40, 50

    all_ns = sorted({p.n for s in series for p in s.points})
    all_vals = [p.value for s in series for p in s.points]
    min_v = min(all_vals) if all_vals else 0
    max_v = max(all_vals) if all_vals else 1
    if min_v == max_v:
        max_v = min_v + 1

    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    def x_pos(n: int) -> float:
        if len(all_ns) == 1:
            return pad_l + pw / 2
        idx = all_ns.index(n)
        return pad_l + idx * pw / (len(all_ns) - 1)

    def y_pos(v: float) -> float:
        return pad_t + ph - (v - min_v) / (max_v - min_v) * ph

    chart_title = title or f"A2 cost curve: {METRICS.get(metric, metric)}"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="system-ui, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        f'<text x="{w/2}" y="24" text-anchor="middle" font-size="14" '
        f'font-weight="600">{chart_title}</text>',
    ]

    # Y axis
    n_ticks = 5
    for i in range(n_ticks + 1):
        v = min_v + (max_v - min_v) * i / n_ticks
        y = y_pos(v)
        label = f"{v:.2f}" if max_v < 10 else f"{v:.0f}"
        lines.append(f'<line x1="{pad_l}" y1="{y}" x2="{w-pad_r}" y2="{y}" '
                      f'stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-8}" y="{y+4}" text-anchor="end" '
                      f'font-size="11" fill="#6b7280">{label}</text>')

    # X axis labels
    for n in all_ns:
        x = x_pos(n)
        lines.append(f'<text x="{x}" y="{h-pad_b+20}" text-anchor="middle" '
                      f'font-size="11" fill="#6b7280">N={n}</text>')
    lines.append(f'<text x="{w/2}" y="{h-5}" text-anchor="middle" '
                  f'font-size="12" fill="#374151">Confirmations (N)</text>')

    # Series
    for si, s in enumerate(series):
        color = COLORS[si % len(COLORS)]
        pts = [(x_pos(p.n), y_pos(p.value)) for p in s.points]
        if len(pts) > 1:
            path_d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}"
                              for i, (x, y) in enumerate(pts))
            lines.append(f'<path d="{path_d}" fill="none" stroke="{color}" '
                          f'stroke-width="2"/>')
        for x, y in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" '
                          f'fill="{color}"/>')

    # Legend
    lx = pad_l + 10
    ly = pad_t + 15
    for si, s in enumerate(series):
        color = COLORS[si % len(COLORS)]
        lines.append(f'<rect x="{lx}" y="{ly + si*18 - 8}" width="12" '
                      f'height="12" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{lx+16}" y="{ly + si*18 + 2}" font-size="11" '
                      f'fill="#374151">{s.name}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="A2 attack cost curve")
    p.add_argument("paths", nargs="+", type=Path, help="a2_summary.json files or folders")
    p.add_argument("--metric", choices=sorted(METRICS), default="mean_queries_on_success")
    p.add_argument("-o", "--out", type=Path, default=None)
    p.add_argument("--title", default=None)
    args = p.parse_args(argv)

    summaries = find_a2_summaries(args.paths)
    if not summaries:
        print("No a2*_summary.json files found.", file=sys.stderr)
        return 1

    runs = [r for s in summaries if (r := parse_a2_summary(s)) is not None]
    if not runs:
        print("No valid A2 summaries parsed.", file=sys.stderr)
        return 1

    series = build_series(runs, args.metric)
    svg = render_svg(series, args.metric, title=args.title)
    out = args.out or Path(f"a2_cost_{args.metric}.svg")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")

    print(f"wrote {out}")
    for s in series:
        pts = ", ".join(f"N={p.n}: {p.value:.3f} ({p.runs} run{'s' if p.runs != 1 else ''})"
                        for p in s.points)
        print(f"  {s.name}: {pts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
