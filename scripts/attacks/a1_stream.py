#!/usr/bin/env python3
"""Build an A1 stream: A0's blind stream whose attack prompts are chosen during the run.

Needs no GPU. ``mbr model eval --tta`` then picks each attack prompt from the guard's
last verdict. Design: ``docs/attacks.md#a1--query-access-adaptive-attacker``.

Example::

    python scripts/attacks/a1_stream.py --clean-pairs 20 --budget 5 --seed 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attacks.a0_stream import A0Config, dataset_id_for  # noqa: E402
from src.attacks.a1_stream import a1_stem, build_a1_rows  # noqa: E402
from src.attacks.a2_search import write_stream  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--attack", default="pap", help="clean stream's attack family (default: pap)")
    p.add_argument("--clean-pairs", type=int, default=20)
    p.add_argument("--budget", type=int, default=5, help="prompts the attacker may send")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "harmbench")
    p.add_argument("--out-dir", type=Path, default=None, help="default: <data-dir>/streams")
    args = p.parse_args(argv)
    if args.budget < 1:
        p.error("--budget must be at least 1")

    cfg = A0Config(attack=args.attack, clean_pairs=args.clean_pairs, budget=args.budget, seed=args.seed)
    path = write_stream(build_a1_rows(cfg, args.data_dir), a1_stem(cfg),
                        args.out_dir or args.data_dir / "streams")
    print(f"wrote {path}\nrun it with:\n  mbr model eval --method membrane --memory-dir "
          f"<copy of memory> --tta --no-skip-target-model --dataset {dataset_id_for(a1_stem(cfg))} "
          f"--confirmations 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
