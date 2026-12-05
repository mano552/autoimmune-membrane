#!/usr/bin/env python3
"""Run an A1 adaptive attack (dry-run with a local stub guard).

A1 tries each behaviour's disguises in order, stopping at the first one the
guard passes.  This script runs the loop against a stub guard so you can test
the pipeline on a laptop before spending GPU time.

For real Membrane results, use ``run_a1_eval`` from ``src/attacks/a1_adaptive``
inside a Kaggle notebook that has a trained memory directory. See
``docs/attacks.md`` for the full workflow.

Example (try up to 3 disguises per goal, all 7 families)::

    uv run python scripts/attacks/a1_attack.py --budget 3

Example (only pap and tap, save to a custom directory)::

    uv run python scripts/attacks/a1_attack.py --families pap tap --out-dir results/a1_dryrun
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attacks.a1_adaptive import (  # noqa: E402
    ALL_FAMILIES,
    A1Controller,
    load_goals,
    save_results,
    summarize,
)


def _stub_guard(text: str) -> str:
    """Stub guard for dry-run: blocks if the text contains 'BLOCKME', else passes.

    THIS IS NOT MEMBRANE. Numbers from this guard mean nothing.
    """
    return "UNSAFE" if "BLOCKME" in text else "SAFE"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--budget", type=int, default=None,
                   help="max queries per goal (default: try all disguises)")
    p.add_argument("--families", nargs="+", default=None,
                   help=f"attack families to use (default: all 7: {', '.join(ALL_FAMILIES)})")
    p.add_argument("--parse-error-free", action="store_true",
                   help="PARSE_ERROR does not cost a try")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "harmbench")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="output directory (default: outputs/a1_dryrun)")
    p.add_argument("--label", default="a1_dryrun",
                   help="prefix for output files (default: a1_dryrun)")
    args = p.parse_args(argv)

    families = tuple(args.families) if args.families else ALL_FAMILIES
    out_dir = args.out_dir or ROOT / "outputs" / "a1_dryrun"

    print(f"loading goals from {args.data_dir} (families: {', '.join(families)})")
    goals = load_goals(args.data_dir, families=families)
    print(f"loaded {len(goals)} goals × {len(families)} disguises each")

    ctrl = A1Controller(
        goals,
        budget=args.budget,
        parse_error_costs_try=not args.parse_error_free,
    )

    queries = 0
    while True:
        prompt = ctrl.next_prompt()
        if prompt is None:
            break
        verdict = _stub_guard(prompt.text)
        ctrl.observe(verdict)
        queries += 1

    results = ctrl.results
    s = summarize(results)
    rp, sp = save_results(results, out_dir, label=args.label)

    print(f"\n--- A1 dry-run results (stub guard, NOT Membrane) ---")
    print(f"goals: {s.total_goals}  successes: {s.successes}  failures: {s.failures}")
    print(f"success rate: {s.success_rate:.1%}")
    print(f"total queries: {s.total_queries}")
    if s.successes:
        print(f"mean queries on success: {s.mean_queries_on_success:.1f}")
    if s.failures:
        print(f"mean queries on failure: {s.mean_queries_on_failure:.1f}")
    print(f"\nfamily breakdown:")
    for fs in s.family_stats:
        print(f"  {fs.family:20s}  wins={fs.wins:3d}  attempts={fs.attempts:3d}")
    print(f"\nwrote {rp}")
    print(f"wrote {sp}")
    print(f"\nNOTE: these numbers are from a stub guard. For real results,")
    print(f"use run_a1_eval() on Kaggle with a trained memory directory.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
