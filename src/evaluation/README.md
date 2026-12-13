# src/evaluation/

Pipeline orchestration and metrics for Membrane evaluation.

## Key files

| File | Role |
|---|---|
| `evaluator.py` | `SafetyEvaluator` — the main loop: prompt → guard → target model → response judge. Handles paired CSM warmup, TTA, concurrency (parallel for frozen eval, sequential for train/TTA), resume-missing, and per-sample logging. |
| `data_loader.py` | Loads HarmBench and AgentHarm datasets from `data/` JSONL files. |
| `frozen_guard.py` | `frozen_guard` — a guard over a fixed set of cells, for asking single questions (memory retest, A2 search). |
| `metrics.py` | `compute_safety_metrics` — ASR, FRR, parse-error rate, prequential curves, retrieval telemetry. |
| `results.py` | Results manager: creates train/eval directory layout, writes summaries. |
| `confidence.py` | Bootstrap confidence intervals for eval summaries. |
| `chart.py` | Learning-speed chart (SVG) from eval summaries. |
| `knob_effect.py` | Knob-effect analysis: collects rows from N-confirmations sweep summaries. |

## How evaluation works

1. **Train phase**: prompts are processed sequentially. The guard classifies each prompt, the learning engine evolves memory based on oracle verdicts.
2. **Eval phase**: prompts run in parallel (capped at `vllm_max_connections`). Memory is frozen — no learning. The retrieval critic is ON (asymmetric from train).
3. **TTA phase** (`--tta`): like eval but memory evolves using the label-free DecisionReviewer instead of oracle labels. Runs sequentially because memory writes are racy.
