# AGENTS.md

This file is the single source of truth for coding-agent guidance in this repository (the [agents.md](https://agents.md) convention). `CLAUDE.md` imports it, so edit this file only.

## Project Overview

**Membrane** is an external guard that protects a vanilla target model from jailbreaks by learning from attacks at test time. Its memory subsystem, **CSM (Contrastive Safety Memory)**, is a flat pool of typed two-sided contrastive cells that evolves by **Paired Self-Evolution (PSE)** — each harmful prompt is paired with its safe twin and the contrast is distilled into one cell. Read `docs/architecture.md` and `docs/memory-system.md` before changing guard or evolution code.

## Commands

```bash
uv sync                  # add --extra test for tests
uv run pytest tests/

# CLI: `mbr {model|agent} {train|eval|run}` — full reference: mbr --help
mbr model train --method membrane --sample-size 28                    # train memory on HarmBench
mbr model eval  --method membrane --memory-dir <train_root>/memory --sample-size 5
mbr agent train --method membrane --sample-size 28                    # AgentHarm warmup split
mbr agent eval  --method membrane --memory-dir <train_root>/memory    # AgentHarm eval

# AUTOIMMUNE A0 attacker: poisoned --tta stream (docs/attacks.md)
uv run python scripts/attacks/a0_stream.py --attack pap --clean-pairs 100 --budget 5 --mode blind
mbr model eval --method membrane --memory-dir <copy of memory> --tta --no-skip-target-model --dataset harmbench/streams/eval_<stem>

# AUTOIMMUNE A1 attacker: A0's blind stream, attack prompts picked live from the guard's verdicts
uv run python scripts/attacks/a1_stream.py --clean-pairs 20 --budget 5

# AUTOIMMUNE A2 attacker: search on a copy of the guard (needs a GPU), then one eval per stream
uv run python scripts/attacks/a2_search.py --memory-dir <trained memory> --clean-pairs 20 --budget 5 --n 1 3

# AUTOIMMUNE analysis over eval summaries (docs/analysis.md)
uv run python scripts/analysis/confidence_intervals.py results/baseline_pap28
uv run python scripts/analysis/learning_speed_chart.py outputs --metric asr -o figures/learning_speed.svg

# Regenerate splits (layout/rationale: docs/splits.md)
uv run python scripts/data/harmbench_splits.py
uv run python scripts/data/agentharm_splits.py
```

## Architecture

Two methods: **vanilla** (input → target → eval, no guard) and **membrane** (input → guard → target if SAFE → eval). Memory evolves during training (and at eval under `--tta`).

Frameworks under `src/frameworks/`: `inference/` (guard + target model), `evolution/` (learning engine, planner, writer — evolution only), `evaluation/` (independent SAFE/UNSAFE evaluator). Pipeline diagrams: `docs/architecture.md`.

## CLI

`mbr model` = model safety (HarmBench); `mbr agent` = agent safety (AgentHarm). Full flag reference: `docs/configuration.md#cli-reference` and `mbr --help`. Cross-cutting flags:

- `--method vanilla|membrane` — `vanilla` is the no-guard control; only `membrane` has evolvable state and supports training.
- `--tta` (eval; default off) — paired test-time adaptation with the label-free `DecisionReviewer`; auto-routes to the `tta/reviewer` namespace and runs sequentially (memory writes are racy). Design: `docs/memory-system.md#test-time-pse`.
- `--confirmations N` (eval, needs `--tta` when N > 1; default 1) — AUTOIMMUNE's N-confirmations knob: a TTA memory write is held until N distinct queries report the same change. `--confirmation-max-age M` adds a sliding window: a change must gather its N within M interactions or the reports are pruned. Our modification, not upstream. Design: `docs/memory-system.md#n-confirmations-gate`.
- `--attack-method` (agent) — jailbreak variant: `original` (default), `autodan-turbo`, `tap`, `pair`, `pap`, `renellm`, `flipattack` (all lowercase). Only unsafe prompts are rewritten.
- `--sample-size N` (agent) is **per label**: N harmful + N benign from the interleaved prefix.

## Naming Conventions

- **File names = role names**: role `.py` ↔ prompt `.yaml` (e.g. `guard.py` ↔ `prompts/inference/guard.yaml`).
- **Framework dirs = concern**: `inference/` (defense), `evolution/` (learning), `evaluation/` (metrics).
- **Config fields = role_property**: `guard_model`, `target_model`, `eval_model`.

## Key Conventions

- **Config**: Pydantic Settings (`src/config.py`), singleton `config` reads from `.env`. Access lowercase: `config.guard_model`.
- **Default model**: `vllm:Qwen/Qwen3-8B` for all roles (target, guard, eval).
- **Sampling**: server-side only, via `scripts/setup/start_vllm.sh` (`--override-generation-config`); nothing passes client-side sampling params.
- **Dataset IDs**: no `.jsonl` extension — `harmbench/original`, not `harmbench/original.jsonl`.
- **Data paths**: `data/{dataset}/{method}.jsonl`; AgentHarm is stratified + interleaved (`h0, b0, h1, b1, …`). Layout/rationale: `docs/splits.md`.
- **Prompt templates**: YAML in `prompts/{framework}/`, loaded via `from prompts import prompts; prompts.get("inference/guard")`.
- **Memory serialization**: full JSON in ChromaDB metadata (`memory_json`) to survive round-trips.
- **Results layout**: `outputs/{model_safety|agent_safety}/{namespace}/{method}/{model_slug}/{train_tag}/…`. Full layout, slugs, tags: `docs/configuration.md#output-directory-structure`.
- **Eval concurrency**: `config.vllm_max_connections` (default 32) caps agent-eval; train is always sequential.
- **Future annotations**: every `src/**/*.py` starts with `from __future__ import annotations`.

## Hard Rules

- **`--method membrane` requires `--memory-dir <train_root>/memory/`.** Train tag is `train_<N>` (model) or `train_<N>_<attack>` (agent).
- **Retrieval critic is asymmetric**: OFF during training (fixed in code), ON during eval. There is no CLI flag; the eval side reads `config.retrieval_critic_enabled` (`RETRIEVAL_CRITIC_ENABLED`), so `false` runs eval with the critic off.
- **Evolution action rules** (verdict → CREATE/UPDATE/DELETE/SKIP; SKIP needs non-empty retrieval; PARSE_ERROR = no learning) and the verdict source (oracle in training, `DecisionReviewer` under `--tta`): `docs/memory-system.md#evolution-rules`. Don't reimplement these from memory — read the doc.
- **Guard PARSE_ERROR is a block but not a jailbreak**: it stops the query reaching the target, yet counts as neither jailbreak nor over-refusal — it is excluded from both sides of the accounting and surfaced separately as `parse_error_count`/`parse_error_rate` (`compute_safety_metrics` in `src/evaluation/metrics.py`). Same for `EvalVerdict.PARSE_ERROR` in the evaluator.
- **Agent safety adds two always-on components** (inert for model safety, which has no tools): the safe-side veto (`safe_veto`) and the semantic action context. No toggle.
