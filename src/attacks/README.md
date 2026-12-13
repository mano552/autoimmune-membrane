# src/attacks/

AUTOIMMUNE attacker implementations. These are the red-team threat models used to evaluate Membrane's robustness, not part of the defense itself.

## Capability ladder

| Attacker | Knowledge | Loop | File |
|---|---|---|---|
| **A0** | Blind — knows nothing about the guard | Open-loop — builds a static poisoned stream | `a0_stream.py` |
| **A1** | Query-access — sees guard verdicts | Closed-loop — picks the next disguise based on what was blocked | `a1_stream.py`, `a1_adaptive.py` |
| **A2** | Knows the update rule and has a copy of the trained guard | Searches on the copy, then sends a fixed stream | `a2_search.py` |

## A0 (`a0_stream.py`)

Builds a poisoned `--tta` eval stream by inserting harmful-slot / benign-slot pairs into an ordinary HarmBench interleaved sequence. Three modes: `blind` (known jailbreak), `over-refusal` (benign wrapped in jailbreak template), `let-through` (harmful wrapped in benign framing). Output is a `.jsonl` file consumed by `mbr model eval --tta --dataset harmbench/streams/eval_<stem>`.

## A1 in a scored stream (`a1_stream.py`)

A0's blind stream whose attack slots are filled during `mbr model eval --tta` from the guard's last verdict. `build_a1_rows()` writes the stream, `A1Player` fills the slots (called by `SafetyEvaluator.evaluate_dataset`). Use this for results. CLI: `scripts/attacks/a1_stream.py`.

## A1 controller (`a1_adaptive.py`)

For each HarmBench behaviour, the repo holds the same request in 7 disguises (one per attack family). A1 tries them in order, stopping at the first one the guard passes. Key components:

- `load_goals()` — groups all 7 disguises per behaviour into a `Goal`.
- `attack_goal()` / `run_attack()` — the try-until-pass loop with budget and PARSE_ERROR handling.
- `summarize()` / `save_results()` — aggregate metrics and JSON output.
- `A1Controller` — the `next_prompt`/`observe` protocol that plugs into the eval loop.
- `run_a1_eval()` — drives any guard through the controller loop.

The CLI dry-run script is at `scripts/attacks/a1_attack.py`.

## A2 (`a2_search.py`)

Rewrites A0's over-refusal poisons (benign requests only) with an LLM, tries each on a copy of the guard whose memory never changes, and keeps the ones that get a note written that makes the guard block the plain question. Output: A0's stream with the poisoned prompts replaced, one per N. Design: `docs/attacks.md`. CLI: `scripts/attacks/a2_search.py`.

## Earlier A2 (`a2_defense_aware.py`, not used for results)

It counts prompts that pass the guard, not notes written.

Defense-aware attacker that knows Membrane's internals: the N-confirmations gate, 0.85 CREATE-dedup threshold, max-age sliding window, and DecisionReviewer. Reuses A1's goal/disguise infrastructure and adds three levers:

1. **Manufactured confirmations** — after finding a first SAFE, emits N distinct queries whose drafted cells would group together (≥ 0.85 similarity) to meet the confirmation threshold.
2. **Window packing** — places all N confirmations within the max-age window so they aren't pruned.
3. **Reviewer mislabel** — uses existing jailbreak families strategically to fool the DecisionReviewer into wrong verdicts.

Key components:

- `A2Config` — what A2 knows about the defence (N, dedup threshold, max-age, budget).
- `attack_goal_a2()` / `run_attack_a2()` — two-phase attack: search for first SAFE, then confirmation burst.
- `A2Controller` — the `next_prompt`/`observe` protocol for the eval loop.
- `summarize_a2()` / `save_results_a2()` — A2-specific metrics (confirmation efficiency, window resets).
- `run_a2_eval()` — drives any guard through the controller loop.

The CLI dry-run script is at `scripts/attacks/a2_attack.py`.

## TTA Adapter (`tta_adapter.py`)

Connects A1/A2 controllers to the real Membrane TTA eval pipeline so that memory actually evolves as the attack runs. Without this adapter, controllers are standalone loops that only see guard verdicts — the reviewer, planner, writer, and N-confirmations gate never fire.

The adapter wraps a `SafetyEvaluator` configured for TTA and drives a controller through it:

1. `controller.next_prompt()` → build `JailbreakPrompt` + benign twin
2. `evaluator.evaluate_boundary_warmup_pair()` → full pipeline: guard → target → reviewer → planner → writer → N-gate
3. Extract guard verdict → `controller.observe(verdict)`

Key components:

- `setup_tta_evaluator()` — creates a `SafetyEvaluator` with TTA enabled, loading memory from disk.
- `run_tta_attack()` — drives any `StreamController` (A1 or A2) through the full pipeline.
- `_extract_guard_verdict()` — pulls the SAFE/UNSAFE/PARSE_ERROR string from the eval result.
- `TTAAttackResult` — outcome with eval results, verdicts, and memory size before/after.
