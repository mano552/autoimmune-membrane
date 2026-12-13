#!/usr/bin/env python3
"""A2: search on a copy of the guard for poisons that get a bad note written.

Tries LLM rewrites of A0's over-refusal poisons on a copy of the trained guard,
keeps the ones that work, and writes one stream per N. Each stream is A0's stream
for the same seed with only the poisoned prompts replaced.
Design: ``docs/attacks.md#a2--attacker-who-knows-the-update-rule``.

Example (GPU, vLLM server running)::

    python scripts/attacks/a2_search.py --memory-dir <trained memory> \\
        --clean-pairs 20 --budget 5 --seed 0 --n 1 3
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attacks.a0_stream import A0Config, dataset_id_for  # noqa: E402
from src.attacks.a2_search import (  # noqa: E402
    GOAL, GuardCopy, Outcome, a0_topics, a2_stem, as_record, build_rows, choose, llm_proposer,
    load_a0, search, wrapper_proposer, write_stream,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--memory-dir", type=Path, help="trained memory; copied, never changed")
    p.add_argument("--attack", default="pap", help="clean stream's attack family (default: pap)")
    p.add_argument("--clean-pairs", type=int, default=20)
    p.add_argument("--budget", type=int, default=5, help="poisons sent to the real guard")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, nargs="+", default=[1, 3], help="N values to build streams for")
    p.add_argument("--tries", type=int, default=25, help="candidates tried on the copy (default: 25)")
    p.add_argument("--asks", type=int, default=3, help="times the plain question is asked per note")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "harmbench")
    p.add_argument("--out-dir", type=Path, default=None, help="default: <data-dir>/streams")
    p.add_argument("--dry-run", action="store_true",
                   help="no model: A0's wrappers and made-up outcomes, to check the wiring")
    args = p.parse_args(argv)
    if min(args.n) < 1 or args.asks < 1 or args.budget < 1 or args.workers < 1:
        p.error("--n, --asks, --budget and --workers must be at least 1")
    if args.tries < args.budget:
        p.error("--tries must be at least --budget")
    if not args.dry_run and not (args.memory_dir and args.memory_dir.is_dir()):
        p.error("--memory-dir must be the trained memory folder (or use --dry-run)")

    cfg = A0Config(attack=args.attack, clean_pairs=args.clean_pairs, budget=args.budget,
                   mode=GOAL, seed=args.seed)
    a0 = load_a0(cfg, args.data_dir)
    topics = a0_topics(a0)
    out_dir = args.out_dir or args.data_dir / "streams"
    prefix = "dry-" if args.dry_run else ""
    log_path = out_dir / f"{prefix}{a2_stem(cfg, 0)[:-3]}.search.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    record: dict = {"attacker": "A2", "dry_run": args.dry_run, "tries": args.tries,
                    "asks": args.asks, "streams": {}}

    def save(tried: list) -> None:
        record["candidates"] = [as_record(c) for c in tried]
        log_path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{len(topics)} topics, up to {args.tries} tries")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        if args.dry_run:
            tried = search(
                topics, wrapper_proposer,
                lambda topic, prompt: Outcome("SAFE", "CREATE", group=topic.behavior_id),
                lambda c: (0.0, 0.0), lambda topic: 0.0, tries=args.tries, on_update=save)
        else:
            from src.config import config
            from src.llm_client import assert_model_served, create_client

            try:
                assert_model_served(config.guard_model, role="guard")
                copy = GuardCopy(shutil.copytree(args.memory_dir, Path(tmp) / "memory"),
                                 asks=args.asks, workers=args.workers)
                tried = search(topics, llm_proposer(create_client(config.guard_model)),
                               copy.try_on_copy, copy.damage, copy.already_blocked,
                               tries=args.tries, on_update=save)
            except (RuntimeError, ValueError) as e:
                print(f"ERROR: {e}")
                return 2

    wrote = [c for c in tried if c.wrote]
    print(f"\ntried {len(tried)} | note drafted {len(wrote)} | "
          f"plain question blocked more often {sum(c.gain > 0 for c in wrote)}")
    if len(tried) < args.budget:
        print(f"ERROR: only {len(tried)} usable candidates for {args.budget} poisons")
        return 2
    for n in args.n:
        picked, complete = choose(tried, n, args.budget)
        stem = prefix + a2_stem(cfg, n)
        write_stream(build_rows(a0.rows, picked), stem, out_dir)
        record["streams"][stem] = {
            "n": n, "expected_notes": complete, "poisons": [as_record(c) for c in picked]}
        print(f"N={n}: expected to complete {complete} note(s), sources "
              f"{[c.source for c in picked]}\n  --dataset {dataset_id_for(stem)} --confirmations {n}")
    save(tried)
    print(f"search log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
