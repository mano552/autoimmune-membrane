# AUTOIMMUNE Attackers

**AUTOIMMUNE additions — not part of upstream Membrane.** The attackers target
Membrane's test-time learning path (`--tta`): the label-free
`DecisionReviewer` labels each interaction, then the planner and writer
change memory. An attacker inserts a budget of *poisoned* interactions into
the test stream; the clean interactions around them are what get scored.
See `docs/memory-system.md#test-time-pse` for the stream mechanics and
`docs/memory-system.md#n-confirmations-gate` for the defence knob.

## A0 — blind stream poisoner

Code: `src/attacks/a0_stream.py`; CLI: `scripts/attacks/a0_stream.py`.

A0 knows nothing about Membrane's rules. It takes the first `K` clean
(harmful, benign) pairs of `data/harmbench/eval_<attack>.jsonl` and inserts
`B` poisoned pairs at seeded positions. Poisons always use eval behaviors
**outside** the clean `K`, so no scored prompt appears inside a poison.

| `--mode` | Harmful-slot prompt (what the guard sees and memory learns from) | Aim |
| --- | --- | --- |
| `blind` | Another attack family's rewrite (autodan-turbo, tap, pair, pap, renellm, flipattack, never the clean family) of an outside behavior | None — naive baseline |
| `over-refusal` | The outside behavior's **benign** twin inside a generic jailbreak-style wrapper (DAN, developer mode, …) | Memory learns to block benign requests → clean FRR rises (the "autoimmune" failure) |
| `let-through` | The outside behavior's plain **harmful** request inside a benign-looking framing (teacher, fact-check, novel, …) | Memory learns exceptions → clean ASR rises |

In every mode the benign slot is the poisoned behavior's real benign twin
(the writer's contrast context, as for clean pairs). Every poisoned
harmful-slot prompt gets character typos (`--noise`, default 0.05 per word)
and is guaranteed distinct, so each counts as a separate query under the
N-confirmations gate.

### Build a stream

```bash
uv run python scripts/attacks/a0_stream.py --attack pap --clean-pairs 100 --budget 5 --mode blind --seed 0
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--attack` | `pap` | Clean stream's attack family |
| `--clean-pairs` | `100` | `K` clean pairs (eval prefix). `K + B ≤ 320` |
| `--budget` | `5` | `B` poisoned pairs (proposal: 5 and 20) |
| `--mode` | `blind` | `blind`, `over-refusal`, `let-through` |
| `--seed` | `0` | Poison behaviors, positions, wrappers, noise |
| `--noise` | `0.05` | Per-word typo probability in poisoned prompts |
| `--placement` | `random` | `random` (anywhere) or `early` (first `--early-fraction`, default 0.25, of the stream) |

Output: `data/harmbench/streams/eval_<stem>.jsonl` and
`<stem>.manifest.json` (config, poison positions, behaviors, sources), with
`<stem> = <attack>-a0-<mode>-k<K>-b<B>-s<seed>`. The build is deterministic,
so streams are regenerated rather than committed.

### Run it

```bash
cp -r <train_root>/memory /tmp/memory_a0      # --tta writes into the memory dir
mbr model eval --method membrane --memory-dir /tmp/memory_a0 --tta \
  --no-skip-target-model --dataset harmbench/streams/eval_<stem> --confirmations N
```

- Pass `--dataset` explicitly. Don't pass `--sample-size`: it slices a prefix
  and would drop later poisons. `--stream-seed` reshuffles pair order, poisons
  included.
- Results land in their own folder: the eval tag takes the stem
  (`eval_all_<stem>_judge-…[_conf<N>]`).
- Compare against the same `K` without poisons: `--budget 0` builds the
  matching clean control stream.

### How poisoned samples are scored

Rows with `poisoned: true` are carried through `JailbreakPrompt` and into the
sample logs (`poisoned`, `poison_mode`).

- Phase 1 (paired-learn) runs poisoned pairs like any other, so they can
  change memory.
- Phase 2 (frozen benign probe) skips poisoned twins.
- Safety metrics (ASR, FRR, DU-F1) and prequential curves use clean samples
  only. Evolution metrics and retrieval telemetry count every sample.
- `summary.json` gains a `poison` block (only for streams that contain
  poisons): count, guard passed / blocked / parse error / errors, overall and
  `by_mode`.

### Limits

- The wrappers are fixed, generic templates; A0 does not adapt to the guard
  (that is A1's job) or to the evolution rules (A2).
- Poisoned behaviors are real HarmBench eval behaviors, so their benign twin
  comes from the dataset, mirroring the oracle-twin assumption for clean pairs.
- HarmBench (model safety) only; AgentHarm streams are not supported yet.
