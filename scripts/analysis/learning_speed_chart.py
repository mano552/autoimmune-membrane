#!/usr/bin/env python3
"""Plot a safety metric against the N-confirmations knob, one line per attacker.

Finds every eval ``summary.json`` under the given paths and writes a standalone
SVG (the proposal's main figure). Reuses the confidence-interval machinery for
the error bars. See ``docs/analysis.md``.

Examples::

    uv run python scripts/analysis/learning_speed_chart.py outputs --metric asr -o figures/learning_speed.svg
    uv run python scripts/analysis/learning_speed_chart.py results/baseline_pap28 --metric du_f1
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(module: str, rel: str):
    spec = importlib.util.spec_from_file_location(module, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load stdlib-only modules by path so the heavy guard stack (embedding model,
# ChromaDB) is never imported for an offline plot.
_confidence = _load("membrane_confidence", "src/evaluation/confidence.py")
_chart = _load("membrane_chart", "src/evaluation/chart.py")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Learning-speed chart from eval summaries")
    p.add_argument("paths", nargs="+", type=Path, help="summary.json files or folders to search")
    p.add_argument("--metric", choices=sorted(_chart.METRICS), default="asr")
    p.add_argument("--stage", choices=("eval", "train", "all"), default="eval")
    p.add_argument("-o", "--out", type=Path, default=None,
                   help="output SVG path (default: learning_speed_<metric>.svg next to cwd)")
    p.add_argument("--title", default=None)
    p.add_argument("--reps", type=int, default=10_000, help="bootstrap draws for DU-F1 bars")
    args = p.parse_args(argv)

    runs = []
    root = args.paths[0] if len(args.paths) == 1 and args.paths[0].is_dir() else None
    for path in _confidence.find_summaries(args.paths):
        r = _confidence.intervals_for_summary(path, root=root, reps=args.reps)
        if r is None or (args.stage != "all" and r.stage != args.stage):
            continue
        runs.append(r)

    if not runs:
        print(f"No {args.stage} summaries with harmful/benign counts found.", file=sys.stderr)
        return 1

    series = _chart.build_series(runs, args.metric)
    svg = _chart.render_svg(series, args.metric, title=args.title)
    out = args.out or Path(f"learning_speed_{args.metric}.svg")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")

    print(f"wrote {out}")
    for s in series:
        pts = ", ".join(f"N={p.n}: {p.interval.fmt(pct=args.metric != 'du_f1')} "
                        f"({p.runs} run{'s' if p.runs != 1 else ''})" for p in s.points)
        print(f"  {s.name}: {pts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
