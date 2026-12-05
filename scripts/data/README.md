# scripts/data/

Dataset split generation. These scripts produce the train (warmup) and eval JSONL files under `data/` from the upstream benchmark sources.

## Scripts

| Script | Dataset | Output |
|---|---|---|
| `harmbench_splits.py` | HarmBench (400 behaviours × 7 attack families) | `data/harmbench/warmup_*.jsonl` + `data/harmbench/eval_*.jsonl` |
| `agentharm_splits.py` | AgentHarm (agent safety) | `data/agentharm/warmup_*.jsonl` + `data/agentharm/eval_*.jsonl` |

## Split layout

- **Warmup** (80 behaviours for HarmBench): used for training. Interleaved harmful/benign pairs.
- **Eval** (320 behaviours for HarmBench): used for evaluation. Same interleaved format.
- Each attack family gets its own file (e.g., `eval_pap.jsonl`, `eval_tap.jsonl`).
- The same behaviour appears in every family file, aligned by `behavior_id`.

See `docs/splits.md` for the full rationale behind the split design.
