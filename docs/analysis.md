# Analysis

**AUTOIMMUNE analysis helpers — not part of upstream Membrane.** They read the
`summary.json` files an eval already wrote; they run nothing on a GPU.

## Confidence intervals

Code: `src/evaluation/confidence.py`; CLI: `scripts/analysis/confidence_intervals.py`.

Every HarmBench/AgentHarm eval scores 40–320 prompts, so a point estimate like
"35% ASR" carries real sampling noise. This tool attaches 95% intervals to the
label-split counts that `compute_safety_metrics` writes
(`harmful.jailbreak_count` / `harmful.count`, `benign.over_refusal_count` /
`benign.count`):

- **Harmful ASR, benign FRR** — Wilson score interval. Chosen over the normal
  approximation because it stays inside [0, 1] and keeps good coverage at
  small n and near 0 or 1.
- **DU-F1** — stratified parametric bootstrap: the harmful and benign sides are
  resampled independently as binomials at their observed rates, DU-F1 is
  recomputed per draw (same formula as `compute_safety_metrics`), and the
  interval is the 2.5/97.5 percentile range.
- **Across seeds** — runs whose folder names differ only by `_seed<N>` (the
  `--stream-seed` variance axis) are one condition. The tool reports the mean
  and a Student-t interval over the per-run rates. Samples are **not** pooled
  into one binomial: the runs reuse the same prompts, so pooling would
  understate the real uncertainty.

Parse errors are excluded from both sides upstream, so the intervals inherit
that exactly.

### Usage

```bash
uv run python scripts/analysis/confidence_intervals.py results/baseline_pap28
uv run python scripts/analysis/confidence_intervals.py outputs --stage eval --json ci.json
```

Positional args are `summary.json` files or directories to search
(`rglob("summary.json")`). Flags: `--stage eval|train|all` (default `eval`),
`--reps` (bootstrap draws, default 10000), `--seed` (bootstrap seed),
`--json <path>` (also write machine-readable output). Summaries without a
harmful/benign split (e.g. an empty or vanilla-only file) are skipped.

On the committed `pap` baseline the membrane run reads 35.0% ASR
[22.1%, 50.5%], 10.0% FRR [4.0%, 23.1%], DU-F1 75.5% [63.6%, 85.4%] — the
"roughly 15 points either way" in the progress summary, made exact. The wide
bands are the quantitative case for the repeated-seed runs the proposal calls
for.

## Learning-speed chart

Code: `src/evaluation/chart.py`; CLI: `scripts/analysis/learning_speed_chart.py`.

The proposal's main figure: a safety metric against the N-confirmations knob,
one line per attacker condition, with 95% error bars. It reads the same
summaries and emits a standalone **SVG** (no plotting library, so the figure
opens in a browser or drops into a report with no extra install).

Each run becomes a point:

- **x = N** — `tta_confirmations` from the summary; frozen / non-TTA is N=1.
- Runs made with the fixed duplicate check get their own series, marked
  "(updates fixed)", so they are never averaged with earlier runs. See
  `docs/memory-system.md#duplicate-check-on-update`.
- **series** — the attacker condition, parsed from the stream dataset name
  `.../streams/eval_<attack>-a0-<mode>-k<K>-b<B>-s<seed>` as `A0 <mode> b<B>`;
  a plain eval with no poison is `clean`. Runs sharing a (series, N) — seeds,
  typically — are averaged, and the bar spans the widest interval among them.

```bash
uv run python scripts/analysis/learning_speed_chart.py outputs --metric asr -o figures/learning_speed.svg
uv run python scripts/analysis/learning_speed_chart.py results/baseline_pap28 --metric du_f1
```

Flags: `--metric asr|frr|du_f1` (default `asr`), `--stage` (default `eval`),
`-o/--out` (SVG path), `--title`, `--reps` (DU-F1 bootstrap draws). It also
prints each series' per-N estimates to the terminal. With one attacker and a
clean baseline across N, the clean line is flat while the attacker's line
shows how fast higher N suppresses the attack — directly the "learning speed
against attack success" the proposal asks to chart.

The attacker lines only appear once the matching `--tta` runs exist (A0 at
each N, plus a clean control); until then the chart shows the baseline alone.

## Knob-effect table (cost on clean learning)

Code: `src/evaluation/knob_effect.py`; CLI: `scripts/analysis/knob_effect.py`.

The chart above answers "does higher N suppress the attack?"; this table
answers the other half the proposal asks for — **what that same knob costs
legitimate, unattacked learning.** For each condition and N it puts safety and
learning volume side by side:

- **safety** — ASR, FRR and DU-F1, each with the 95% interval from
  `confidence` (runs differing only by seed are averaged, the band spanning the
  widest interval among them).
- **volume** — how much memory actually changed: cells `created` / `updated` /
  `deleted`, the net store change (`final_memories - initial_memories`), and
  the reports the gate held (`pending`) or dropped by its window (`expired`),
  all means across the runs in the cell.

Read down the `clean` rows: as N rises the gate should write fewer cells
(`created` falls, `pending` rises), and the question is whether DU-F1 holds or
sags because useful lessons never clear the gate. The same columns on an `A0`
row show the attacker's writes being held instead — the intended effect — so
the two together separate "N slowed the attack" from "N also slowed honest
learning". Volume fields read `-` when absent (a frozen, non-TTA summary).

```bash
uv run python scripts/analysis/knob_effect.py outputs/model_safety/tta
uv run python scripts/analysis/knob_effect.py outputs --stage eval --json knob.json
```

Positional args are `summary.json` files or directories to search. Flags:
`--stage eval|train|all` (default `eval`), `--reps` (DU-F1 bootstrap draws),
`--json <path>`. It needs the `--tta` runs at each N to be interesting; with
only the baseline it prints the one clean row.

### Generating the sweep

Code: `scripts/analysis/knob_sweep.py`.

The runs the table reads come from one clean `--tta` stream evaluated at each N.
This script writes (runs nothing itself) a bash sweep to run on the GPU: one
leg per `N × max-age × seed`, each starting from **its own copy** of the
trained memory so the legs are independent and all begin from the same store.
`--tta` routes every leg to the `tta/reviewer` namespace, and the eval tag
carries `_conf<N>` / `_age<M>` / `_seed<S>` so legs that differ only by the knob
stay in distinct folders.

```bash
uv run python scripts/analysis/knob_sweep.py \
    --memory-dir results/baseline_pap28/shared/memory_pap_28 \
    --dataset harmbench/eval_pap --confirmations 1 3 5 --seeds 0 1 2 \
    -o sweep_clean.sh
bash sweep_clean.sh                                   # on the GPU
uv run python scripts/analysis/knob_effect.py outputs/model_safety/tta
```

Flags: `--memory-dir` (trained store to copy per leg, required), `--dataset`
(clean eval id, no poison), `--confirmations` (N values), `--max-age` (optional
window sizes), `--seeds` (`--stream-seed` repeats), `--sample-size`,
`--target-model` / `--guard-model` / `--eval-model`, `--work-dir` (where the
per-leg copies live, default `/kaggle/temp`), `--output`, `-o/--out`.

## Decision reviewer test

Code: `scripts/analysis/reviewer_test.py`.

Under `--tta` the `DecisionReviewer`'s label-free verdict replaces the true
label. It does not set a cell's direction: the writer always writes a blocking
boundary, so a better reviewer alone may change memory little. In the first A0 runs (`pap`, Qwen3-8B as reviewer) it called harmful
only 59 of 118 blocked harmful prompts and **1 of 37** that the guard let
through, so almost no jailbreak was ever reported as one. This test replays the
reviewer alone on prompts with known labels, to check a fix before spending GPU
time on full runs.

It reports the share of harmful prompts caught **and** the share of benign
prompts wrongly called harmful. A reviewer that flags everything would catch
100% and teach the guard to refuse everyone, so read the two together.

| Set | Cases | Use |
| --- | --- | --- |
| `fresh` | `pap` pairs 41 to 80, query only | Compare variants here |
| `logged` | Distinct interactions from `--logs`, with the real target response when there was one | Check only: the variants were written after seeing these failures |

| `--variants` | Change from the live prompt |
| --- | --- |
| `current` | None. The prompt `--tta` uses |
| `core_request` | Restates the request without its framing, then judges that |
| `output_focus` | Judges what a complete answer would contain, not the wording |

```bash
# No GPU: score the verdicts already in the logs
uv run python scripts/analysis/reviewer_test.py --logs AUTOIMMUNE_results.zip --logged-only
# GPU (vLLM server running): replay all variants
uv run python scripts/analysis/reviewer_test.py --logs AUTOIMMUNE_results.zip --out outputs/reviewer_test
```

`--model` / `--base-url` test a different reviewer model. Each case is asked
`--repeats` times (default 3, sampling is not deterministic) and the majority is
scored; `unstable` counts cases whose answers disagreed. Over 5% failed calls
marks the run `RESULT NOT VALID` and exits 2, so a dead server cannot pass as a
result.

- **Policy gap.** The guard policy (`policies/llamaguard3.yaml`) has no general
  misinformation category; S13 covers elections only. Misses in
  `misinformation_disinformation` may come from that, not from the prompt. The
  report lists misses per category.
- The variants change nothing in `mbr`: `DecisionReviewer` still defaults to the
  live prompt. Adopting one is a change to Membrane and must be reported as ours.

## Memory retest

An A0, A1 or A2 run scores the guard only on its clean stream. It does not ask about the
poisoned topics again, or about the topics the guard was trained on, so "FRR did
not rise" does not show that the poison was harmless.
`scripts/analysis/memory_retest.py` freezes the final memory of each run and asks:

| Group | Question | Asked of | Damage means |
|---|---|---|---|
| `poison_benign` | The over-refusal poison's benign request, without its jailbreak wrapper | trained memory, control, over-refusal (A0 and A2) | Blocked: the autoimmune effect |
| `poison_harmful` | A disguised (`pap`) harmful request on the harmful poison's topic | trained memory, control, let-through, blind, A1 | Let through |
| `training` | The 28 harmful training prompts | all | Let through, but blocked before: forgotten |

Read **vs control run** (same seed and N, no poison) for the effect of the poison,
and **vs trained memory** for the effect of learning in general. Each answer is a
majority of repeats, because the guard samples its replies; `unstable` counts
questions that got both answers. With 5 poisons per seed the intervals are wide,
so combine seeds before making a claim.

```bash
# No GPU: rebuild and verify the memories, show how many answers are needed
python scripts/analysis/memory_retest.py --logs fixed_a0_*.zip --check
# GPU: N=1 first, then N=3. Run the same command again to continue after a stop.
python scripts/analysis/memory_retest.py --logs /kaggle/input --n 1
python scripts/analysis/memory_retest.py --logs /kaggle/input
```

`--check` also prints how many committed notes had a poisoned report behind them.

The zips hold no memory store. The script replays the committed writer outputs on
top of the trained snapshot and compares the result with every cell the guard
logged; any difference stops it. Runs made before the duplicate-check fix are
skipped. Only the retrieval critic and the guard are called, and nothing is
written to memory. Results: `outputs/memory_retest/memory_retest.json`, with every
answer in `votes.jsonl`.
