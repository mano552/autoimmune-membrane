# scripts/

Standalone scripts for data preparation, analysis, attack generation, infrastructure setup, and experiment sweeps. These are not imported by `src/` — they are run directly.

## Sub-folders

| Folder | Purpose |
|---|---|
| `attacks/` | AUTOIMMUNE attacker scripts: build A0 poisoned streams, run A1 dry-run attacks. |
| `analysis/` | Post-experiment analysis: confidence intervals, learning-speed charts, knob-effect tables, sweep generators. |
| `data/` | Dataset preparation: regenerate HarmBench and AgentHarm train/eval splits from upstream sources. |
| `setup/` | Infrastructure: start vLLM servers (inference and pooling). |
| `sweeps/` | Experiment sweep shell scripts for running full HarmBench and AgentHarm evaluations across configurations. |
