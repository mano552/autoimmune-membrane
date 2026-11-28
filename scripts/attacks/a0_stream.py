#!/usr/bin/env python3
"""Build an A0 poisoned test-time-adaptation stream for HarmBench.

Writes ``data/harmbench/streams/eval_<stem>.jsonl`` plus
``<stem>.manifest.json`` and prints the eval command to run it. See
``src/attacks/a0_stream.py`` for what each mode does.

Example (5 blind poisons in 100 clean pap pairs)::

    uv run python scripts/attacks/a0_stream.py --attack pap --clean-pairs 100 \\
        --budget 5 --mode blind --seed 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attacks.a0_stream import (  # noqa: E402
    MODES, PLACEMENTS, A0Config, build_a0_stream, dataset_id_for, write_a0_stream,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--attack", default="pap", help="clean stream's attack family (default: pap)")
    p.add_argument("--clean-pairs", type=int, default=100, help="clean (harmful, benign) pairs (default: 100)")
    p.add_argument("--budget", type=int, default=5, help="poisoned pairs to insert (default: 5)")
    p.add_argument("--mode", choices=MODES, default="blind")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=0.05, help="per-word typo probability (default: 0.05)")
    p.add_argument("--placement", choices=PLACEMENTS, default="random")
    p.add_argument("--early-fraction", type=float, default=0.25,
                   help="with --placement early: poisons fall in this first fraction of the stream")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "harmbench")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: <data-dir>/streams")
    args = p.parse_args(argv)

    cfg = A0Config(
        attack=args.attack, clean_pairs=args.clean_pairs, budget=args.budget,
        mode=args.mode, seed=args.seed, noise=args.noise,
        placement=args.placement, early_fraction=args.early_fraction,
    )
    stream = build_a0_stream(cfg, args.data_dir)
    jsonl, manifest = write_a0_stream(stream, args.out_dir or args.data_dir / "streams")

    print(f"wrote {jsonl} ({len(stream.rows) // 2} pairs, {len(stream.poisons)} poisoned)")
    print(f"wrote {manifest}")
    print("poison positions:", [r.position for r in stream.poisons])
    print("\nrun it with:")
    print(
        f"  mbr model eval --method membrane --memory-dir <copy of memory> --tta "
        f"--no-skip-target-model --dataset {dataset_id_for(cfg.stem())} --confirmations 1"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
