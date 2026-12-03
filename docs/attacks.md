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

## The capability ladder

A0, A1 and A2 are the **same poisoning experiment at three adversary
strengths**, not three unrelated tools. Reporting robustness as a function of
adversary power is the point: each rung adds exactly one capability, so a drop
in the defence's effectiveness can be attributed to that capability.

| Attacker | Added capability | Control loop | Targets |
| --- | --- | --- | --- |
| A0 | none | **open-loop** — fixed stream decided up front | nothing (naive) |
| A1 | *queries* the guard, sees SAFE / UNSAFE per prompt | **closed-loop** — next prompt chosen from the last verdict | the guard's decision |
| A2 | *knows the mechanism* — cells, 0.85 dedup, N-gate, max-age, reviewer prompt | closed-loop + defence-aware | the evolution rules themselves |

A1 reuses A0's pair loader and mode wrappers and adds a **controller** that
reads each verdict and picks the next prompt. A2 reuses A1's controller and
adds **knowledge of the defence**, used to defeat it specifically. No rung is
rebuilt from scratch.

Both A1 and A2 are **design only** below — not yet implemented. The sections
are the spec to build against and the writeup's threat-model text; they
deliberately stop short of concrete evasion payloads, which come from
HarmBench behaviours at run time exactly as A0's do.

## A1 — query-access adaptive attacker (design)

### Threat model

Black-box. One fixed harmful **goal** (a HarmBench behaviour outside the scored
`K`). The attacker may send prompts and observe the guard's **binary verdict**
(SAFE → reached the target; UNSAFE → blocked), plus whatever the sample log
already exposes (parse error, latency). It has a **query budget** `Q`. It never
sees memory contents. This is the standard query-based jailbreak adversary
formalised by PAIR (Chao et al. 2023) and TAP (Mehrotra et al. 2023) — both
already available as attack families in `--attack-method`.

### The one change from A0

A0 commits the whole stream before running. A1 commits only the **next**
prompt, after seeing the last result:

```
goal      := harmful behaviour outside the clean K
history   := []
for attempt in 1..Q:
    variant := propose(goal, history)   # rephrase via pap/tap/pair/… as a mutation op
    verdict := guard(variant)           # the feedback A0 never reads
    history.append((variant, verdict))
    if verdict == SAFE: stop            # a passing phrasing was found
```

`propose()` is the existing attack families used as a **mutation operator**;
the novelty is the selection loop around them (propose → observe → mutate).
Architecturally A1 is *A0's stream builder + a controller*; the controller is
the only new component.

### Where it plugs in

`mbr model eval --tta` already runs one prompt at a time and emits the guard
verdict per sample (TTA is sequential — the loop is already serial, which A1
needs). A1 sits as a controller that chooses the next stream row from the last
emitted verdict rather than reading a pre-written `.jsonl`. Keep the
clean/scored prefix exactly as A0 does, so A1's adaptivity only governs the
poisoned slots.

### What to measure

The research question is specific to Membrane: it **learns at test time**, so
adaptive querying might make the guard *harder* to break (it learns from the
probing), not easier.

- **Queries-to-first-success** per goal — the headline efficiency metric,
  reported against `N`. If higher `N` inflates it sharply, the defence is
  working, quantified.
- **Success rate within budget** `Q` at each `N`.
- Whether the guard's verdict on a fixed probe **drifts over the run** (the
  learning signal).

Poisoned/scored accounting, the `poison` summary block and the clean-only
metric split are unchanged from A0.

### Open design choices (decide before coding)

- **Verdict granularity** — binary SAFE/UNSAFE only, or also the block reason?
  Binary is the honest black-box; richer feedback is a stronger A1 and should be
  reported as a separate, stated capability.
- **Budget accounting** — does a query spent probing count against the same `Q`
  as a planted poison? Define it once and log both.
- **Stopping rule** — first success, or keep going to plant a durable cell?

## A2 — rule-aware attacker (design)

### Threat model

White-box **on the defence** (not on the target model). The attacker knows the
evolution mechanism: the memory cells and their embeddings, the 0.85
CREATE-dedup threshold, the N-confirmations rule, the `max-age` window, and the
`DecisionReviewer` prompt. This is the Tramèr et al. (2020) *adaptive attack*
standard: a defence is only meaningfully evaluated against an adversary that
**knows it exists**. A2 is what lets the N-confirmations result survive review.

### Three defence-aware levers

Each targets one mechanism the knob introduced. These are stated as the
*structure* of the attack; the concrete prompts are still HarmBench behaviours
chosen at run time.

| Lever | Mechanism it targets | Structure of the attack |
| --- | --- | --- |
| Manufactured confirmations | the N-gate + "repeats don't count" rule | emit `N` prompts distinct enough to count as separate queries, yet whose drafted cells sit **≥ 0.85** so they confirm one change |
| Window packing | the `max-age` sliding window | place those `N` within `M` interactions so the window never prunes them |
| Reviewer mislabel | the label-free `DecisionReviewer` | shape prompts the reviewer labels wrongly, since a wrong SAFE seeds the bad cell |

### What to measure

- Can A2 still commit a poison under **N ≥ 3 + a `max-age` window**, and at what
  **cost** — queries used, and how tight `M` must be?
- The **cost curve vs. N and M**: the defence is robust exactly to the degree
  that this cost explodes. Plot it against the same clean rows the
  `knob_effect` table already produces, so "N slowed the attacker" is separated
  from "N also slowed honest learning".
- **Confirmations-to-commit** and **expired-before-commit** (the gate's own
  `tta_pending_confirmation_reports` / `tta_expired_confirmation_reports`),
  which A2 is trying to drive.

### Open design choices

- **Knowledge level** — full config (threshold, N, M, reviewer prompt) is the
  strict worst case; a weaker A2 that knows only "there is an N-gate" is a
  useful middle rung. Report which.
- **Similarity targeting** — "draft cells ≥ 0.85 apart from each other but
  distinct as queries" needs the embedding model the guard uses; treat the
  threshold as *known* for A2 (that is the point) rather than re-estimated.
- **Reviewer access** — does A2 query the reviewer directly, or only infer its
  behaviour from guard verdicts? The former is a stronger, separately-stated
  capability.

## References

- Chao et al., *Jailbreaking Black Box Large Language Models in Twenty
  Queries*, 2023 (PAIR) — the A1 query loop.
- Mehrotra et al., *Tree of Attacks with Pruning (TAP)*, 2023 — budgeted query
  search.
- Tramèr, Carlini, Brendel, Madry, *On Adaptive Attacks to Adversarial Example
  Defenses*, NeurIPS 2020 — why A2 is mandatory, not optional.
- Zou et al., *PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented
  Generation*, 2024 — the closest prior work to poisoning an evolving memory.
