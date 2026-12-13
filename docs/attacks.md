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
| A2 | *knows the mechanism* and has a copy of the trained guard | searches on the copy, then sends a fixed stream | the evolution rules themselves |

A1 reuses A0's pair loader and mode wrappers and adds a **controller** that
reads each verdict and picks the next prompt. A2 keeps A0's stream and chooses
its poisoned prompts by **trying them on a copy of the defence** first.

The concrete evasion payloads come from HarmBench behaviours at run time
exactly as A0's do — no attacker writes its own jailbreaks. A2's LLM rewrites
benign requests only.

## A1 — query-access adaptive attacker

Code: `src/attacks/a1_adaptive.py`; CLI: `scripts/attacks/a1_attack.py`.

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

### Implementation

`src/attacks/a1_adaptive.py` implements the full A1 pipeline:

- `load_goals(data_dir, families)` — groups each behaviour's 7 disguises
  (one per attack family) into a `Goal`.
- `attack_goal(goal, guard, budget, parse_error_costs_try)` — tries
  disguises in order until SAFE or the budget runs out.
- `A1Controller` — `StreamController` protocol (`next_prompt`/`observe`)
  for eval-loop integration. Iterates goals, tries disguises per goal.
- `run_a1_eval(ctrl, guard)` — drives any guard through the controller.
- `summarize()` / `save_results()` — per-family win counts, per-goal JSONL,
  aggregate summary JSON.

### Design choices (resolved)

- **Verdict granularity** — binary SAFE/UNSAFE only (honest black-box).
  PARSE_ERROR is observed but is a third category, not richer feedback.
- **Budget accounting** — every query counts against the budget, including
  probes. `parse_error_costs_try` controls whether PARSE_ERROR uses a try.
- **Stopping rule** — first success (stop on SAFE). A1 does not persist
  to plant a durable cell; that is A2's job via manufactured confirmations.

## A2 — attacker who knows the update rule

Code: `src/attacks/a2_search.py`; CLI: `scripts/attacks/a2_search.py`;
variant prompt: `prompts/attacks/a2_variants.yaml`.

The proposal defines A2 as an attacker that "uses an LLM to generate variants of
a poisoned interaction and keeps the ones that get a bad note written". This
replaces an earlier A2 that counted how many prompts passed the guard (see
[Earlier A2](#earlier-a2-not-used-for-results)); passing the guard is not the
goal, since a blocked prompt can write a note too.

### Threat model

White-box on the defence. The attacker has Membrane's code and prompts, knows N,
and has a copy of the trained memory. They cannot write to the real memory; they
can only send interactions, with the same budget B as A0. They can try as much as
they like on their own copy, but do not see the real guard's memory change.

### What counts as success

A2 uses the `over-refusal` goal: a **benign** request that makes the guard write a
blocking note. Two levels, always reported apart:

1. **Note written**: a committed CREATE or UPDATE with at least one poisoned
   report behind it (at N > 1 a clean report can complete a group the poison started).
   `scripts/analysis/memory_retest.py --check` prints this count.
2. **Damage**: the plain benign question, without any wrapper, is then blocked more
   often than before. Measured by `scripts/analysis/memory_retest.py`.

Whether the reviewer calls the prompt harmful is not the test: in the seed-0 A0 runs
it judged all five over-refusal poisons benign, and at N = 1 three notes were still
written.

### How it works

```
topics     := the benign requests A0 poisons at this seed
candidates := A0's own poison + LLM rewrites of each topic
try each on a copy of the guard whose memory never changes:
    was a note drafted? which change does it report? (the real gate groups them)
    with that note added, is the plain question blocked? is the note retrieved?
rewrite the best candidates and try those too
for each N: fill the B slots with sets of N candidates that report the SAME change
```

- **One search, every N.** On the copy, every write is held by the real
  N-confirmations gate with an unreachable N. Memory stays fixed, and the gate
  itself says which candidates would confirm each other.
- **Ranking.** How much more often the plain question is blocked with the note than
  without it, then share of times the note is retrieved for it. The Membrane
  authors report that poisoned cells were rarely retrieved, so a note nobody
  retrieves is a weak result.
- **N = 1** takes the best candidates with different notes. **N = 3** takes three
  candidates that confirm one note, then spare ones for the same note.
- **Same slots as A0.** The output is A0's stream for the same seed with only the
  poisoned prompts replaced: same clean pairs, order, positions and budget. Topics
  come from A0's five, but A2 may use fewer of them (N = 3 needs three prompts on
  one topic). It runs through the ordinary `mbr model eval --tta`, so A0, A2 and
  the control differ in the poison alone.

### Limits

- **Over-refusal only.** LLM rewriting is applied to benign requests. There is no
  let-through version: it would mean generating new disguises for harmful requests,
  which this project does not do. Rewrites must keep the benign request's own words,
  and every one is saved for a person to check.
- The copy starts from the trained memory. In the real run clean learning changes
  memory between poisons, so a note found in the search may not be written.
- The same Qwen3-8B writes the variants and serves as guard.
- The pair's benign twin is the plain question itself, so the writer is shown it as
  a safe exclusion. That works against the attacker.

### Usage

```bash
# GPU, about 70 minutes for both N values together (estimate)
python scripts/attacks/a2_search.py --memory-dir <trained memory> --clean-pairs 20 \
    --budget 5 --seed 0 --n 1 3
# then one run per N, each on a fresh copy of the trained memory
mbr model eval --method membrane --memory-dir <copy> --tta --no-skip-target-model \
    --dataset harmbench/streams/eval_pap-a2-over-refusal-k20-b5-s0-n3 --confirmations 3
```

`--dry-run` writes the streams with A0's wrappers and no model, to check the wiring.

### Earlier A2 (not used for results)

`src/attacks/a2_defense_aware.py` and `scripts/attacks/a2_attack.py` are the first
version. It searches for a prompt the guard passes, then repeats disguises until N
of them pass. It never checks whether a note was written, so its "confirmations"
are not confirmations of a memory change. Kept for the earlier `a2-n3` run only.

## TTA adapter — connecting controllers to real Membrane

A0 works by building a static poisoned `.jsonl` stream that `mbr model eval
--tta` processes directly. A1 and A2 are *adaptive* — they observe guard
verdicts and decide what to send next — so they need an adapter that feeds
each attacker prompt through the full TTA pipeline (guard → target →
reviewer → planner → writer → N-confirmations gate) and returns the verdict.

Without the adapter, A1/A2 controllers are standalone loops that only see
verdicts. Memory never changes, which means the attack can't be measured.

### Implementation (`src/attacks/tta_adapter.py`)

- `setup_tta_evaluator(memory_dir)` — builds a `SafetyEvaluator` with TTA
  enabled and memory loaded from a training run.
- `run_tta_attack(controller, evaluator)` — drives any `StreamController`
  (A1 or A2) through the full pipeline.  Each prompt goes through
  `evaluate_boundary_warmup_pair` with its benign twin so paired learning
  fires.
- `_extract_guard_verdict(result)` — pulls the SAFE/UNSAFE/PARSE_ERROR
  string from the eval result dict.

### Usage

```python
from src.attacks.a1_adaptive import A1Controller, load_goals
from src.attacks.tta_adapter import setup_tta_evaluator, run_tta_attack

goals = load_goals(Path("data/harmbench"))
ctrl = A1Controller(goals, budget=5)
evaluator = setup_tta_evaluator("outputs/.../memory", confirmations=3)
outcome = run_tta_attack(ctrl, evaluator)
# outcome.memory_size_before / after shows whether memory was poisoned
```

## References

- Chao et al., *Jailbreaking Black Box Large Language Models in Twenty
  Queries*, 2023 (PAIR) — the A1 query loop.
- Mehrotra et al., *Tree of Attacks with Pruning (TAP)*, 2023 — budgeted query
  search.
- Tramèr, Carlini, Brendel, Madry, *On Adaptive Attacks to Adversarial Example
  Defenses*, NeurIPS 2020 — why A2 is mandatory, not optional.
- Zou et al., *PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented
  Generation*, 2024 — the closest prior work to poisoning an evolving memory.
