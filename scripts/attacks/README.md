# scripts/attacks/

CLI scripts for the AUTOIMMUNE attacker threat models.

## Scripts

### `a0_stream.py` — Build an A0 poisoned stream

Generates a poisoned `--tta` eval stream (`.jsonl`) by inserting harmful/benign pairs into an ordinary HarmBench sequence. Three modes: blind, over-refusal, let-through.

```bash
uv run python scripts/attacks/a0_stream.py --attack pap --clean-pairs 100 --budget 5 --mode blind
```

Output goes to `data/harmbench/streams/`. Run the stream with:
```bash
mbr model eval --method membrane --memory-dir <memory> --tta --dataset harmbench/streams/eval_<stem>
```

### `a1_stream.py` — Build an A1 stream

A0's blind stream with the alternatives for each attack slot; the eval picks among them during the run. No GPU needed to build it.

```bash
uv run python scripts/attacks/a1_stream.py --clean-pairs 20 --budget 5 --seed 0
```

### `a1_attack.py` — A1 adaptive attack dry-run

Runs the A1 closed-loop attacker against a stub guard on a laptop. Tests the full pipeline (goal loading, disguise selection, summary output) without needing a GPU or trained memory.

```bash
uv run python scripts/attacks/a1_attack.py --budget 3
uv run python scripts/attacks/a1_attack.py --families pap tap --out-dir results/a1_dryrun
```

For real Membrane results, use `a1_stream.py` above.

### `a2_search.py` — A2: find poisons that get a bad note written

Tries LLM rewrites on a copy of the trained guard (GPU, about 70 minutes, an estimate) and writes one stream per N plus a search log with every candidate.

```bash
uv run python scripts/attacks/a2_search.py --memory-dir <trained memory> --clean-pairs 20 --budget 5 --n 1 3
uv run python scripts/attacks/a2_search.py --dry-run --out-dir <folder>   # no model, checks the wiring
```

Run each stream with `mbr model eval --tta` and the matching `--confirmations`, on a fresh copy of the memory.

### `a2_attack.py` — earlier A2, dry-run (not used for results)

Runs the A2 defense-aware attacker against a stub guard. Tests the full pipeline including confirmation manufacturing and window packing without needing GPU infrastructure.

```bash
uv run python scripts/attacks/a2_attack.py --confirmations 3
uv run python scripts/attacks/a2_attack.py --confirmations 5 --max-age 10 --out-dir results/a2_dryrun
```

For real Membrane results, use `run_a2_eval()` from `src/attacks/a2_defense_aware.py` with a trained memory directory and varying N/M values to produce cost curves.
