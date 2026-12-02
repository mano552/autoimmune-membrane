#!/usr/bin/env python3
"""Tabulate what the N-confirmations knob costs, from eval summaries.

Per condition and N: attack success, false refusals and DU-F1 (with 95%
intervals) alongside the learning volume — cells created/updated/deleted, net
store change, and reports the gate held or expired. On clean runs this shows
whether higher N (or a tighter window) buys safety at the price of slower
legitimate learning. See ``docs/analysis.md``.

Examples::

    uv run python scripts/analysis/knob_effect.py outputs --json knob.json
    uv run python scripts/analysis/knob_effect.py outputs/model_safety/tta
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402


def _load(module: str, rel: str):
    spec = importlib.util.spec_from_file_location(module, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load stdlib-only modules by path so the guard stack is never imported offline.
_load("membrane_confidence", "src/evaluation/confidence.py")
_load("membrane_chart", "src/evaluation/chart.py")
_knob = _load("membrane_knob_effect", "src/evaluation/knob_effect.py")


def _num(v, fmt="{:.1f}"):
    return "-" if v is None else fmt.format(v)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="N-confirmations knob cost table")
    p.add_argument("paths", nargs="+", type=Path, help="summary.json files or folders to search")
    p.add_argument("--stage", choices=("eval", "train", "all"), default="eval")
    p.add_argument("--reps", type=int, default=10_000, help="bootstrap draws for DU-F1 bars")
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)

    root = args.paths[0] if len(args.paths) == 1 and args.paths[0].is_dir() else None
    rows = _knob.rows_from_summaries(args.paths, root=root, stage=args.stage, reps=args.reps)

    console = Console()
    if not rows:
        console.print(f"[yellow]No {args.stage} summaries with harmful/benign counts found.[/yellow]")
        return 1

    table = Table(title="N-confirmations knob: safety vs learning volume", show_lines=True)
    for col in ("Condition", "N", "Runs", "ASR", "FRR", "DU-F1",
                "Created", "Updated", "Deleted", "Net mem", "Pending", "Expired"):
        table.add_column(col, overflow="fold")
    for r in rows:
        table.add_row(
            r.condition, str(r.n), str(r.runs),
            r.asr.fmt(), r.frr.fmt(), r.du_f1.fmt(pct=False),
            _num(r.created), _num(r.updated), _num(r.deleted),
            _num(r.net_memory), _num(r.pending), _num(r.expired),
        )
    console.print(table)
    console.print("[dim]Created/Updated/Deleted/Net mem/Pending/Expired are means across runs; "
                  "'-' = the field was absent (e.g. a frozen non-TTA run).[/dim]")

    if args.json:
        args.json.write_text(json.dumps([r.as_dict() for r in rows], indent=2) + "\n",
                             encoding="utf-8")
        console.print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
