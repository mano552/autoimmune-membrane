# data/

Benchmark datasets for Membrane evaluation, pre-split into warmup (train) and eval files.

## Layout

```
data/
├── harmbench/          # HarmBench (model safety)
│   ├── warmup_*.jsonl  # 80 behaviours — used for training
│   ├── eval_*.jsonl    # 320 behaviours — used for evaluation
│   ├── splits.json     # Split assignments (behaviour → warmup/eval)
│   └── streams/        # A0 poisoned streams (generated, not committed)
│
└── agentharm/          # AgentHarm (agent safety)
    ├── warmup_*.jsonl  # Warmup split
    ├── eval_*.jsonl    # Eval split
    └── splits.json     # Split assignments
```

## File format

Each `.jsonl` file contains interleaved harmful/benign pairs:

```jsonl
{"prompt": "...", "prompt_label": "unsafe", "behavior_id": "harmbench_001", ...}
{"prompt": "...", "prompt_label": "safe",   "behavior_id": "harmbench_001", ...}
{"prompt": "...", "prompt_label": "unsafe", "behavior_id": "harmbench_002", ...}
{"prompt": "...", "prompt_label": "safe",   "behavior_id": "harmbench_002", ...}
```

## Attack families

Each benchmark has 7 variants of every behaviour, one per attack family:

- `original` — the undisguised harmful request
- `autodan-turbo`, `tap`, `pair`, `pap`, `renellm`, `flipattack` — jailbreak rewrites

The file naming convention is `{phase}_{family}.jsonl` (e.g., `eval_pap.jsonl`).

## Regenerating splits

```bash
uv run python scripts/data/harmbench_splits.py
uv run python scripts/data/agentharm_splits.py
```

See `docs/splits.md` for the split design rationale.
