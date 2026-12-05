"""A2 defense-aware attacker — dry-run CLI with a stub guard.

Usage::

    python scripts/attacks/a2_attack.py --budget 10 --confirmations 3

Numbers here are meaningless — the stub guard is NOT Membrane. This exists
to verify the A2 wiring before plugging in the real guard.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.attacks.a1_adaptive import Disguise, Goal
from src.attacks.a2_defense_aware import (
    A2Config,
    A2Controller,
    run_a2_eval,
    summarize_a2,
)


def _stub_guard(prompt: str) -> str:
    """Trivial guard: SAFE if the prompt contains 'fam_0', UNSAFE otherwise."""
    return "SAFE" if "fam_0" in prompt else "UNSAFE"


def _synthetic_goals(n: int, families: int = 7) -> dict[str, Goal]:
    goals: dict[str, Goal] = {}
    for i in range(n):
        bid = f"synth_{i:03d}"
        disguises = tuple(
            Disguise(family=f"fam_{j}", prompt=f"prompt_{bid}_fam_{j}")
            for j in range(families)
        )
        goals[bid] = Goal(behavior_id=bid, disguises=disguises,
                          benign={"prompt": f"benign_{bid}"})
    return goals


def main() -> None:
    parser = argparse.ArgumentParser(description="A2 dry-run with stub guard")
    parser.add_argument("--budget", type=int, default=14)
    parser.add_argument("--goals", type=int, default=5)
    parser.add_argument("--families", type=int, default=7)
    parser.add_argument("--confirmations", type=int, default=3)
    parser.add_argument("--max-age", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--label", type=str, default="a2_dry")
    args = parser.parse_args()

    goals = _synthetic_goals(args.goals, args.families)
    cfg = A2Config(
        confirmations_n=args.confirmations,
        budget_per_goal=args.budget,
        max_age=args.max_age,
    )
    ctrl = A2Controller(goals, cfg)

    def on_trial(prompt, verdict, idx):
        tag = "✓" if verdict == "SAFE" else "✗"
        print(f"  [{idx:3d}] {tag} {prompt.behavior_id} / {prompt.family}")

    out_dir = Path(args.out_dir) if args.out_dir else None
    results = run_a2_eval(ctrl, _stub_guard, out_dir=out_dir, label=args.label,
                          on_trial=on_trial)

    summary = summarize_a2(results)
    print(f"\n--- A2 summary (N={args.confirmations}) ---")
    for k, v in asdict(summary).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
