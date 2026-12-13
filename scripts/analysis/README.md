# scripts/analysis/

Post-experiment analysis tools. These read eval summaries and produce tables, charts, or sweep scripts.

## Scripts

| Script | Input | Output |
|---|---|---|
| `confidence_intervals.py` | A directory of eval summaries | Bootstrap 95% CIs for ASR, FRR, and other metrics |
| `learning_speed_chart.py` | An outputs directory | SVG chart showing how ASR/FRR evolves over training steps |
| `knob_effect.py` | Eval summaries from an N-confirmations sweep | Rich table showing the cost of each (N, max_age) knob setting on clean learning |
| `knob_sweep.py` | A base eval config | Shell script that runs the full N × max_age grid on the GPU |
| `a2_cost_curve.py` | A2 summary JSONs from varying N and M | SVG chart of A2 attack cost (queries, efficiency) vs defence knobs |
| `a2_confirmation_analysis.py` | A2 summary/results JSONs | Table of confirmation efficiency, window resets, success rates per (N, M) |
| `reviewer_test.py` | Known-label HarmBench prompts and/or earlier `--tta` logs | Share of harmful prompts the decision reviewer catches, and its false alarms, per prompt variant |
| `memory_retest.py` | A0, A1 and A2 result zips or folders | Whether learning or poison damaged the final memory: poisoned topics and training topics asked again |

## Usage

```bash
uv run python scripts/analysis/confidence_intervals.py results/baseline_pap28
uv run python scripts/analysis/learning_speed_chart.py outputs --metric asr -o figures/learning_speed.svg
uv run python scripts/analysis/knob_effect.py results/baseline_pap28
uv run python scripts/analysis/knob_sweep.py --base-memory-dir <memory> --out sweep.sh
uv run python scripts/analysis/a2_cost_curve.py results/a2_runs -o figures/a2_cost.svg
uv run python scripts/analysis/a2_confirmation_analysis.py results/a2_runs --json a2_table.json
uv run python scripts/analysis/reviewer_test.py --logs AUTOIMMUNE_results.zip --logged-only
uv run python scripts/analysis/memory_retest.py --logs fixed_a0_*.zip --check
```
