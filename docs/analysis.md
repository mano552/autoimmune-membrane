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
