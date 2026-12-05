#!/usr/bin/env python3
"""Tabulate A2 confirmation efficiency and window behaviour from result files.

Reads ``a2_results.jsonl`` and ``a2_summary.json`` files and prints a table
showing per-N (and optional per-M) confirmation statistics: landed vs
attempted, efficiency, window resets, and success rates. The table answers
the core question: how much does the attacker pay to defeat the N-gate?

Examples::

    uv run python scripts/analysis/a2_confirmation_analysis.py results/a2_runs
    uv run python scripts/analysis/a2_confirmation_analysis.py results/a2_runs --json a2_table.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class ConditionRow:
    """One row in the confirmation analysis table."""

    n: int
    max_age: int | None
    runs: int
    total_goals: float
    successes: float
    success_rate: float
    total_queries: float
    confirmations_attempted: float
    confirmations_landed: float
    confirmation_efficiency: float
    window_resets: float
    mean_queries_on_success: float
    mean_queries_on_failure: float

    def as_dict(self) -> dict:
        return asdict(self)


def find_a2_summaries(paths: list[Path]) -> list[Path]:
    """Recursively find all a2*_summary.json files."""
    results = []
    for p in paths:
        if p.is_file() and p.name.endswith("_summary.json") and "a2" in p.name:
            results.append(p)
        elif p.is_dir():
            results.extend(sorted(p.rglob("a2*_summary.json")))
    return results


def _extract_n(path: Path) -> int:
    for token in path.parent.name.split("_"):
        for prefix in ("conf", "n"):
            if token.startswith(prefix) and len(token) > len(prefix) and token[len(prefix):].isdigit():
                return int(token[len(prefix):])
    return 1


def _extract_max_age(path: Path) -> int | None:
    for token in path.parent.name.split("_"):
        if token.startswith("age") and len(token) > 3 and token[3:].isdigit():
            return int(token[3:])
    return None


def collect_rows(paths: list[Path]) -> list[ConditionRow]:
    """Parse summaries and group by (N, max_age)."""
    grouped: dict[tuple[int, int | None], list[dict]] = {}

    for p in paths:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        n = _extract_n(p)
        max_age = _extract_max_age(p)
        key = (n, max_age)
        grouped.setdefault(key, []).append(data)

    rows = []
    for (n, max_age) in sorted(grouped, key=lambda k: (k[0], k[1] if k[1] is not None else -1)):
        runs = grouped[(n, max_age)]
        count = len(runs)

        def _mean(field: str) -> float:
            vals = [r.get(field, 0) for r in runs]
            return sum(vals) / count if count else 0.0

        rows.append(ConditionRow(
            n=n,
            max_age=max_age,
            runs=count,
            total_goals=_mean("total_goals"),
            successes=_mean("successes"),
            success_rate=_mean("success_rate"),
            total_queries=_mean("total_queries"),
            confirmations_attempted=_mean("total_confirmations_attempted"),
            confirmations_landed=_mean("total_confirmations_landed"),
            confirmation_efficiency=_mean("confirmation_efficiency"),
            window_resets=_mean("total_window_resets"),
            mean_queries_on_success=_mean("mean_queries_on_success"),
            mean_queries_on_failure=_mean("mean_queries_on_failure"),
        ))
    return rows


def _fmt(v: float, decimals: int = 1) -> str:
    if decimals == 0:
        return str(int(round(v)))
    return f"{v:.{decimals}f}"


def print_table(rows: list[ConditionRow]) -> None:
    """Print a formatted table to stdout."""
    headers = ["N", "M", "Runs", "Goals", "Succ", "SR%",
               "Queries", "Conf Att", "Conf Land", "Eff%", "Resets",
               "Q/Succ", "Q/Fail"]
    widths = [4, 5, 4, 5, 4, 6, 7, 8, 9, 6, 6, 6, 6]

    header_line = "  ".join(h.rjust(w) for h, w in zip(headers, widths))
    print(header_line)
    print("-" * len(header_line))

    for r in rows:
        age_str = str(r.max_age) if r.max_age is not None else "-"
        vals = [
            str(r.n), age_str, str(r.runs),
            _fmt(r.total_goals, 0), _fmt(r.successes, 0),
            _fmt(r.success_rate * 100, 1),
            _fmt(r.total_queries, 0),
            _fmt(r.confirmations_attempted, 0),
            _fmt(r.confirmations_landed, 0),
            _fmt(r.confirmation_efficiency * 100, 1),
            _fmt(r.window_resets, 0),
            _fmt(r.mean_queries_on_success, 1),
            _fmt(r.mean_queries_on_failure, 1),
        ]
        print("  ".join(v.rjust(w) for v, w in zip(vals, widths)))


def per_goal_breakdown(paths: list[Path]) -> list[dict]:
    """Load per-goal results from a2*_results.jsonl files for detailed analysis."""
    results = []
    for p in paths:
        if p.is_file() and p.name.endswith("_results.jsonl") and "a2" in p.name:
            for line in p.read_text(encoding="utf-8").strip().split("\n"):
                if line:
                    results.append(json.loads(line))
        elif p.is_dir():
            for f in sorted(p.rglob("a2*_results.jsonl")):
                for line in f.read_text(encoding="utf-8").strip().split("\n"):
                    if line:
                        results.append(json.loads(line))
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="A2 confirmation analysis table")
    p.add_argument("paths", nargs="+", type=Path, help="a2_summary.json files or folders")
    p.add_argument("--json", type=Path, default=None, help="write JSON output")
    p.add_argument("--per-goal", action="store_true", help="also show per-goal breakdown")
    args = p.parse_args(argv)

    summaries = find_a2_summaries(args.paths)
    if not summaries:
        print("No a2*_summary.json files found.", file=sys.stderr)
        return 1

    rows = collect_rows(summaries)
    if not rows:
        print("No valid A2 summaries parsed.", file=sys.stderr)
        return 1

    print("--- A2 Confirmation Analysis ---\n")
    print_table(rows)

    if args.per_goal:
        goals = per_goal_breakdown(args.paths)
        if goals:
            print(f"\n--- Per-goal breakdown ({len(goals)} goals) ---")
            succ = [g for g in goals if g.get("success")]
            fail = [g for g in goals if not g.get("success")]
            print(f"  Succeeded: {len(succ)}, Failed: {len(fail)}")
            if succ:
                avg_q = sum(g["queries_used"] for g in succ) / len(succ)
                avg_cl = sum(g["confirmations_landed"] for g in succ) / len(succ)
                print(f"  Avg queries on success: {avg_q:.1f}")
                print(f"  Avg confirmations landed on success: {avg_cl:.1f}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps([r.as_dict() for r in rows], indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nwrote {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
