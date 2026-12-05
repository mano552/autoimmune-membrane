# scripts/sweeps/

Experiment sweep shell scripts that run full benchmark evaluations across multiple configurations.

## Scripts

| Script | Benchmark | What it sweeps |
|---|---|---|
| `harmbench.sh` | HarmBench (model safety) | Train + eval for each attack family, with and without TTA, across N-confirmations settings. |
| `agentharm.sh` | AgentHarm (agent safety) | Train + eval for each attack method, with the same configuration grid. |

These are meant to run on a Kaggle GPU notebook as a batch job. Each script calls `mbr model` or `mbr agent` commands in sequence.
