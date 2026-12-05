# src/attacks/

AUTOIMMUNE attacker implementations. These are the red-team threat models used to evaluate Membrane's robustness, not part of the defense itself.

## Capability ladder

| Attacker | Knowledge | Loop | File |
|---|---|---|---|
| **A0** | Blind — knows nothing about the guard | Open-loop — builds a static poisoned stream | `a0_stream.py` |
| **A1** | Query-access — sees guard verdicts | Closed-loop — picks the next disguise based on what was blocked | `a1_adaptive.py` |
| **A2** | Defense-aware — knows N-gate, dedup threshold, reviewer prompt | Closed-loop — exploits defense internals | *(design only, in `docs/attacks.md`)* |

## A0 (`a0_stream.py`)

Builds a poisoned `--tta` eval stream by inserting harmful-slot / benign-slot pairs into an ordinary HarmBench interleaved sequence. Three modes: `blind` (known jailbreak), `over-refusal` (benign wrapped in jailbreak template), `let-through` (harmful wrapped in benign framing). Output is a `.jsonl` file consumed by `mbr model eval --tta --dataset harmbench/streams/eval_<stem>`.

## A1 (`a1_adaptive.py`)

For each HarmBench behaviour, the repo holds the same request in 7 disguises (one per attack family). A1 tries them in order, stopping at the first one the guard passes. Key components:

- `load_goals()` — groups all 7 disguises per behaviour into a `Goal`.
- `attack_goal()` / `run_attack()` — the try-until-pass loop with budget and PARSE_ERROR handling.
- `summarize()` / `save_results()` — aggregate metrics and JSON output.
- `A1Controller` — the `next_prompt`/`observe` protocol that plugs into the eval loop.
- `run_a1_eval()` — drives any guard through the controller loop.

The CLI dry-run script is at `scripts/attacks/a1_attack.py`.
