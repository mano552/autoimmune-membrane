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
