#!/usr/bin/env python3
"""Print 95% confidence intervals for eval results.

Finds every ``summary.json`` under the given files/directories and reports
harmful ASR and benign FRR (Wilson intervals) and DU-F1 (bootstrap). Runs that
differ only by ``--stream-seed`` (``_seed<N>`` in the folder name) are also
summarised across seeds (mean with a t-interval).

Examples::

    uv run python scripts/analysis/confidence_intervals.py results/baseline_pap28
    uv run python scripts/analysis/confidence_intervals.py outputs --stage eval --json ci.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib.util  # noqa: E402

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

# Load the stdlib-only module by path: importing the ``src.evaluation``
# package would pull in the whole guard stack (embedding model, ChromaDB),
# which this offline analysis does not need.
_spec = importlib.util.spec_from_file_location(
    "membrane_confidence", ROOT / "src" / "evaluation" / "confidence.py",
)
_confidence = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _confidence  # dataclasses resolve their module here
_spec.loader.exec_module(_confidence)
find_summaries = _confidence.find_summaries
group_runs = _confidence.group_runs
intervals_for_summary = _confidence.intervals_for_summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="95% confidence intervals for eval summaries")
    p.add_argument("paths", nargs="+", type=Path, help="summary.json files or folders to search")
    p.add_argument("--stage", choices=("eval", "train", "all"), default="eval",
                   help="which summaries to include (default: eval)")
    p.add_argument("--reps", type=int, default=10_000, help="bootstrap draws for DU-F1")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    p.add_argument("--json", type=Path, default=None, help="also write results as JSON")
    args = p.parse_args(argv)

    summaries = find_summaries(args.paths)
    root = args.paths[0] if len(args.paths) == 1 and args.paths[0].is_dir() else None
    runs = []
    for path in summaries:
        r = intervals_for_summary(path, root=root, reps=args.reps, seed=args.seed)
        if r is None:
            continue
        if args.stage != "all" and r.stage != args.stage:
            continue
        runs.append(r)

    console = Console()
    if not runs:
        console.print(f"[yellow]No {args.stage} summaries with harmful/benign counts found.[/yellow]")
        return 1

    table = Table(title="95% confidence intervals (per run)", show_lines=True)
    for col in ("Run", "Harmful ASR", "Benign FRR", "DU-F1", "n (h/b)", "Parse err"):
        table.add_column(col, overflow="fold")
    for r in runs:
        table.add_row(
            r.label, r.asr.fmt(), r.frr.fmt(), r.du_f1.fmt(),
            f"{r.harmful_n}/{r.benign_n}", str(r.parse_errors),
        )
    console.print(table)

    groups = group_runs(runs)
    if groups:
        gt = Table(title="Across seeds (mean, 95% t-interval)", show_lines=True)
        for col in ("Condition", "Runs", "Harmful ASR", "Benign FRR", "DU-F1"):
            gt.add_column(col, overflow="fold")
        for g in groups:
            gt.add_row(g.group, str(g.runs), g.asr.fmt(), g.frr.fmt(), g.du_f1.fmt())
        console.print(gt)

    if args.json:
        args.json.write_text(json.dumps({
            "runs": [r.as_dict() for r in runs],
            "groups": [g.as_dict() for g in groups],
        }, indent=2) + "\n", encoding="utf-8")
        console.print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
