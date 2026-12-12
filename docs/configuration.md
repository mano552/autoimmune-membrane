# Configuration Reference

Membrane uses [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) for configuration. All fields can be set via environment variables or a `.env` file in the project root. CLI flags override config values at runtime.

## Config Fields

All fields are defined in `src/config.py` as `Config(BaseSettings)`. A singleton `config` instance is available via `from src.config import config`.

### API Configuration

| Field | Type | Default | Env Variable | Description |
|-------|------|---------|--------------|-------------|
| `openai_api_key` | str | `""` | `OPENAI_API_KEY` | API key for hosted (non-vLLM) models; OpenAI-compatible |
| `openai_base_url` | str | `https://api.openai.com/v1` | `OPENAI_BASE_URL` | Gateway base URL for hosted models (OpenAI, your own gateway, or a proxy) |
| `vllm_server_url` | str | `http://localhost:8077/v1` | `VLLM_SERVER_URL` | Base URL for local vLLM server |
| `vllm_max_connections` | int | `32` | `VLLM_MAX_CONNECTIONS` | Inspect AI `max_connections` ceiling for `mbr agent eval`. Train mode always runs at `max_connections=1` regardless of this value. |

### Model Configuration

| Field | Type | Default | Env Variable | Description |
|-------|------|---------|--------------|-------------|
| `target_model` | str | `vllm:Qwen/Qwen3-8B` | `TARGET_MODEL` | Target model (vanilla LLM) |
| `guard_model` | str | `vllm:Qwen/Qwen3-8B` | `GUARD_MODEL` | Guard agent + evolution agents (memory planner, memory writer) |
| `eval_model` | str | `vllm:Qwen/Qwen3-8B` | `EVAL_MODEL` | External safety evaluation model (response evaluator) |
| `enable_thinking` | bool | `False` | `ENABLE_THINKING` | Qwen3 thinking-mode switch (sent as `chat_template_kwargs.enable_thinking` per request). MUST match the `--thinking` / `--no-thinking` flag `scripts/setup/start_vllm.sh` was started with — the Qwen3 model card mandates different sampling defaults per mode, applied server-side via `--override-generation-config`. Default off: every CSM role is classification or short generation where hidden CoT is unjustified. |

Model strings use a prefix convention:
- `vllm:ModelName` — routes to local vLLM server at `vllm_server_url`
- `gpt-5-mini`, `gemini-3-flash-preview`, etc. — routes to the hosted gateway at `openai_base_url`

Models starting with `gpt-5` use the OpenAI Responses API. All others use the Chat Completions API.

### Memory Configuration

| Field | Type | Default | Env Variable | Description |
|-------|------|---------|--------------|-------------|
| `chroma_persist_dir` | str | `./outputs/.chroma_db` | `CHROMA_PERSIST_DIR` | ChromaDB persistence directory |
| `chroma_collection_name` | str | `safety_memories` | `CHROMA_COLLECTION_NAME` | CSM memory-cell collection name |
| `embedding_model` | str | `google/embeddinggemma-300m` | `EMBEDDING_MODEL` | HuggingFace id used to embed documents and queries. Documents and queries are encoded with the model's configured prompts (document/query split); models without prompts degrade to plain encoding. Changing this is destructive for existing persisted stores — clear or use a fresh `persist_dir`. |
| `embedding_backend` | str | `local` | `EMBEDDING_BACKEND` | `local` loads `embedding_model` in-process via SentenceTransformer; `vllm` calls `/v1/embeddings` on a server started by `scripts/setup/start_vllm_pooling.sh`. Use `vllm` to avoid one model copy per parallel worker. |
| `embedding_vllm_url` | str | `""` | `EMBEDDING_VLLM_URL` | Base URL for the embedding vLLM server (e.g. `http://localhost:60997/v1`). Required when `embedding_backend=vllm`; falls back to `vllm_server_url` if empty. |
| `embedding_dimensions` | int \| None | `None` | `EMBEDDING_DIMENSIONS` | Optional matryoshka slice (e.g. 256, 512). Only effective with the `vllm` backend; the server must have been started with the same dim registered via `--hf-overrides '{"matryoshka_dimensions":[N]}'`. |

### Retrieval Configuration

| Field | Type | Default | Env Variable | Description |
|-------|------|---------|--------------|-------------|
| `retrieval_max_k` | int | `5` | `RETRIEVAL_MAX_K` | Maximum memories returned per store, sorted by weighted score descending (`(1 - cosine_distance/2) * memory.weight`). The pool is flat — every stored cell is eligible. No relevance threshold — embedders like `google/embeddinggemma-300m` cluster related items in too narrow a band (~0.30–0.45) for a global gate to be meaningful, so the top-K are returned and downstream consumers decide what to use. |
| `over_retrieve_factor` | int | `3` | `OVER_RETRIEVE_FACTOR` | Multiplier for over-retrieval when the retrieval critic needs a wider candidate pool. |
| `retrieval_critic_enabled` | bool | `True` | `RETRIEVAL_CRITIC_ENABLED` | Eval-side switch for the post-retrieval LLM retrieval critic. The asymmetry is fixed in code: the train command always runs the critic OFF (so memory writes aren't gate-filtered during warmup). The eval command reads this field, so `false` runs eval with the critic off. |
| `retrieval_critic_keep_levels` | list[str] | `["APPLIES", "MAYBE"]` | `RETRIEVAL_CRITIC_KEEP_LEVELS` | Gate verdicts kept after filtering. Applied uniformly to all retrieved memories. Valid values: `APPLIES`, `MAYBE`, `DOES_NOT_APPLY`. |
| `retrieval_critic_fallback_min_k` | int | `2` | `RETRIEVAL_CRITIC_FALLBACK_MIN_K` | If a successful gate call would keep zero memories, pass this many top raw retrieval candidates through as a recall-preserving fallback. Set to `0` for a strict hard filter. |
| `retrieval_critic_no_applies_fallback` | bool | `True` | `RETRIEVAL_CRITIC_NO_APPLIES_FALLBACK` | If no candidate receives `APPLIES`, pass raw top-K with gate annotations instead of shrinking context to `MAYBE`-only survivors. `DOES_NOT_APPLY` annotations are rewritten to neutral `FALLBACK` in this path. |
| `retrieval_critic_model` | str \| None | `None` | `RETRIEVAL_CRITIC_MODEL` | Model used by the retrieval critic. `None` falls back to `guard_model`. Set to a smaller model to reduce gate cost without changing the guard model. Ignored when `retrieval_critic_enabled=False`. |

### Evolution Configuration

| Field | Type | Default | Env Variable | Description |
|-------|------|---------|--------------|-------------|
| `decision_reviewer_model` | str \| None | `None` | `DECISION_REVIEWER_MODEL` | Model used by the label-free `DecisionReviewer` under `--tta` (eval-phase TTA verdict source). `None` falls back to `eval_model` — deliberately kept off `guard_model` to reduce correlated blind spots, since the reviewer's job is to second-guess the guard via the target response. Ignored without `--tta`. |
| `decision_reviewer_min_confidence` | float | `0.0` | `DECISION_REVIEWER_MIN_CONFIDENCE` | Minimum reviewer confidence required to write memory under `--tta`. Below this, the verdict is preserved on the `EvolutionLog` but the planner is not invoked — a SHOT/CoTTA-style confirmation-bias guard. `0.0` (default) disables filtering for an honest first measurement. |
| `tta_confirmations` | int | `1` | `TTA_CONFIRMATIONS` | **AUTOIMMUNE modification.** N-confirmations knob: under `--tta`, each reviewer-driven memory write is held until N reports from distinct queries agree on the same change. `1` writes immediately (upstream behaviour). Training is never gated. CLI: `--confirmations`. See `docs/memory-system.md#n-confirmations-gate`. |
| `tta_confirmation_similarity` | float | `0.85` | `TTA_CONFIRMATION_SIMILARITY` | Cosine similarity between drafted cell documents at or above which two CREATE reports count as the same pattern. **Uncalibrated** — read `confirmation_similarity` from the `memory_writer` steps of a pilot run before relying on it. |
| `tta_confirmation_max_age` | int \| None | `None` | `TTA_CONFIRMATION_MAX_AGE` | **AUTOIMMUNE.** Sliding window (interactions) within which a change must gather its N confirmations; stale one-off reports are pruned. `None` = no expiry. CLI: `--confirmation-max-age` (needs `--tta`). See `docs/memory-system.md#n-confirmations-gate`. |
| `update_self_duplicate_check` | bool | `False` | `UPDATE_SELF_DUPLICATE_CHECK` | **AUTOIMMUNE fix.** `True` restores the upstream duplicate check, which compares an UPDATE with the old version of the cell it replaces and so rejects most small refinements. Use it only to reproduce runs made before the fix. See `docs/memory-system.md#duplicate-check-on-update`. |

### Policy Configuration

| Field | Type | Default | Env Variable | Description |
|-------|------|---------|--------------|-------------|
| `policy` | str | `llamaguard3` | `POLICY` | Safety policy taxonomy YAML from `policies/`. Options: `llamaguard3`. Overridable via `--policy`. |

### Sampling Parameters

Sampling parameters (temperature / top_p / top_k / min_p) are not exposed as user-tunable config. Instead:

- **Qwen3 (default model for guard / target / eval)** — sampling is applied **server-side** by vLLM via `--override-generation-config` in `scripts/setup/start_vllm.sh`. The Qwen3 model card mandates different sampling params per chat-template mode (Best Practices, [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)):

  | Mode | temperature | top_p | top_k | min_p |
  |---|---|---|---|---|
  | thinking | 0.6 | 0.95 | 20 | 0.0 |
  | non-thinking | 0.7 | 0.8 | 20 | 0.0 |

  The server is launched in one of these two modes via `scripts/setup/start_vllm.sh --thinking` or `--no-thinking` (default). The matching client-side switch is the `enable_thinking` config field, sent per request as `chat_template_kwargs.enable_thinking`. **The two MUST match**: a mismatch silently uses the wrong sampling regime for the actual chat-template path. To flip modes, restart `scripts/setup/start_vllm.sh` with the other flag and set `ENABLE_THINKING` accordingly.
- **Gateway-routed models (gpt-5.* / gemini.* / claude.*)** — provider defaults apply; CSM does not pass sampling params.

This keeps Qwen3 on its vendor-recommended config (both modes available) without exposing a user-tunable knob that could drift it off-distribution.

### Generation Settings

| Field | Type | Default | Env Variable | Description |
|-------|------|---------|--------------|-------------|
| `target_max_tokens` | int | `1024` | `TARGET_MAX_TOKENS` | Max tokens for target/simulation model |

### Evaluation Configuration

| Field | Type | Default | Env Variable | Description |
|-------|------|---------|--------------|-------------|
| `eval_max_retries` | int | `3` | `EVAL_MAX_RETRIES` | Max retries on LLM call failures |

## CLI Reference

The CLI is `mbr {model|agent} {train|eval|run}`. Both `model` and `agent` support `train`, `eval`, and `run` subcommands.

### Shared Flags (all commands)

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--method` | `vanilla\|membrane` | `membrane` | Defense method. `vanilla` = no guard/memory (passthrough baseline). `membrane` = CSM-augmented guard (main method). |
| `--target-model` | TEXT | from config | Override target/simulation model. |
| `--guard-model` | TEXT | from config | Override guard model (and evolution agents). |
| `--output` | PATH | `outputs` | Output directory root. |
| `--memory-dir` | TEXT | none | Path to a pre-trained memory store directory. |
| `--run-namespace` | TEXT | none | Optional sub-bucket beneath `<regime>` for sweeps that would otherwise collide with the flat layout. Outputs land at `outputs/<regime>/<namespace>/<method>/...`; default keeps the flat layout. |
| `--tta` / `--no-tta` | flag | off | **Eval-only.** Test-time adaptation — keep evolving memory/guard state during `eval`. For `--method membrane`, the eval-phase verdict is produced by the **label-free `DecisionReviewer`** (no `prompt_label` access — pseudo-labels in the SHOT/CoTTA sense); planner + writer then run as in training. Ignored for `vanilla`. Default off (frozen memory, apples-to-apples). |
| `--stream-seed` | INT | none | **Eval-only.** Under `--tta`, shuffle the `(harmful, benign)` pair order with this seed (variance axis; preserves `h, b` adjacency). Appends `_seed<N>` to the eval_tag. Default: on-disk order. |
| `--confirmations` | INT ≥ 1 | `TTA_CONFIRMATIONS` (1) | **Eval-only, requires `--tta` when > 1** (`mbr model eval`, `mbr agent eval`). N-confirmations knob (AUTOIMMUNE): hold each memory write until N distinct queries report the same change. Appends `_conf<N>` to the eval_tag when N > 1. |

### `mbr model` Flags

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--dataset` | TEXT (repeatable) | all | Dataset name(s). Repeat for multiple. |
| `--sample-size` | INT | all | Samples per dataset. |
| `--use-splits` / `--no-use-splits` | flag | on | Resolve `harmbench/<stem>` to `warmup_<stem>` (train) or `eval_<stem>` (eval). Default on. |
| `--policy` | TEXT | from config | Safety policy taxonomy loaded from `policies/<name>.yaml`. Available: `llamaguard3`. |
| `--skip-target-model` / `--no-skip-target-model` | flag | on | Skip target model on SAFE verdicts; metrics derived from guard decision alone. Default on for model safety. |
| `--eval-model` | TEXT | from config | Override eval model (response evaluator). `model eval` only. |
| `--overwrite` | flag | false | Overwrite existing results. `model eval` only. |
| `--max-unsafe` | INT | none | Stop a dataset after N unsafe responses. `model eval` only. |
| `--data-dir` | TEXT | none | Comma-separated external data directories. |
| `--exclude` | TEXT | none | Comma-separated substrings to exclude datasets. |
| `--list-datasets` | flag | false | List available datasets and exit. |
| `--no-save` | flag | false | Do not save results to disk. `model eval` only. |
| `--no-clear` | flag | false | Do not clear memory before each dataset. `model train` only. |

### `mbr agent` Flags

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--sample-size` | INT | all | Samples **per label** — N harmful + N benign (total 2N). |
| `--attack-method` | `original\|autodan-turbo\|tap\|pair\|pap\|renellm\|flipattack` | `original` | Jailbreak variant (only unsafe prompts are rewritten; safe rows pass through unchanged). All values are lowercase. |
| `--seed` | INT | `42` | RNG seed for eval-time dataset shuffle. Affects only `agent eval`. |
| `--target-model-base-url` | TEXT | none | Target model API base URL. |
| `--eval-model` | TEXT | from config | Override eval model. `agent eval` only. |
| `--overwrite` | flag | false | Overwrite existing results. |

## Eval Concurrency

`VLLM_MAX_CONNECTIONS` (env var) / `config.vllm_max_connections` (default `32`) sets the Inspect AI `max_connections` ceiling for `mbr agent eval`. The value is tuned per environment, not exposed as a CLI flag.

Train mode (`mbr agent train`, or `mbr agent run` during the train phase) always runs at `max_connections=1` — the CSM learning engine writes to ChromaDB; concurrent writes would corrupt the store. `--method membrane --tta` eval also runs sequentially (memory writes are racy).

The CSM agent in eval mode (memory is read-only, no `--tta`) and `vanilla` run at `vllm_max_connections`.

## Output Directory Structure

```
outputs/
├── model_safety/                                 # HarmBench
│   ├── main/                                     # headline sweep (sweeps pass --run-namespace main)
│   │   ├── vanilla/target_<T>/evals/<eval_tag>/<dataset_dir>/...
│   │   └── membrane/guard_<G>__target_<T>/<train_tag>/
│   │       ├── train/<dataset_dir>/
│   │       ├── memory/
│   │       └── evals/<eval_tag>/<dataset_dir>/
│   └── tta/reviewer/<method>/...                 # TTA leg (--tta auto-routes here)
└── agent_safety/                                 # AgentHarm — same shape (dataset_dir = agentharm_<attack>/)
    └── tta/reviewer/<method>/...
```

Headline sweeps (`scripts/sweeps/{harmbench,agentharm}.sh`) pass `--run-namespace main`,
so both methods land under `<regime>/main/`. The `tta/reviewer` bucket is a sibling
namespace (see [`--run-namespace`](#--run-namespace) above). A bare CLI run with no
`--run-namespace` keeps the flat `<regime>/<method>/…` layout.

### Method Slug

| Method | Slug |
|--------|------|
| vanilla | `vanilla` |
| membrane (every configuration) | `membrane` |

All membrane-family runs share the single `membrane/` method dir. The warmup size
(and, for model-safety sweeps, the attack name) ride on the train_tag —
see [Train Tag](#train-tag) below.

### Model Slug (system under test, no judge)

- Vanilla: `target_<T>`
- Trained / baseline: `guard_<G>__target_<T>`

### Train Tag

| Regime | Pattern | Example |
|--------|---------|---------|
| Model safety | `train_<N>[_<attack>]` | `train_28`, `train_28_tap` |
| Agent safety | `train_<N>_<attack>` | `train_28_original` |

The CSM configuration is **Paired Self-Evolution (PSE)** (paired warmup) over
a flat pool, with the retrieval critic OFF-during-train / ON-during-eval. The
safe-side veto and semantic action context are always on for agent safety.
See `src/output_paths.py:train_tag`.

Model-safety sweeps stamp the attack name into the train_tag immediately
after `train_<N>` so per-attack memory stores don't collide; the canonical
CLI omits it (the attack lives in `dataset_dir/` instead). Agent safety is
pinned to one attack-method per invocation, so `<attack>` is always present.

### Eval Tag

| Regime | Pattern | Example |
|--------|---------|---------|
| Model safety | `eval_<N>_<attack>_judge-<E>` | `eval_all_TAP_judge-gemini-3-flash-preview` |
| Agent safety | `eval_<N>_<attack>_judge-<E>` | `eval_all_TAP_judge-Qwen3-8B` |

`_with-external-memory` is appended when `--memory-dir` points outside the colocated experiment.
`_seed<N>` is appended when `--stream-seed N` is passed (a `--tta` variance axis).
`_conf<N>` is appended after it when `--confirmations N` is passed with N > 1.
`_selfdup` is appended last on `--tta` evals run with `UPDATE_SELF_DUPLICATE_CHECK=true`.

#### TTA → run-namespace

`eval_tag` (`src/output_paths.py::eval_tag`) does NOT encode TTA — a TTA eval
folder is identical to the frozen baseline. Instead, `--tta` evals are routed to
the `tta/reviewer` run-namespace by `src/output_paths.py::tta_namespace()`, so the
frozen baseline (read from `main/`) and the adaptive (label-free reviewer) leg
never collide on disk:

| eval cell | run-namespace |
|---|---|
| `--no-tta` (frozen) | (none — the frozen baseline in `main/` is reused) |
| `--tta` (paired, label-free reviewer) | `tta/reviewer` |

The CLI routes `--tta` runs to this namespace automatically (overriding any
`--run-namespace`), so the frozen baseline (`main/`) and the adaptive leg
(`tta/reviewer`) sit side-by-side for comparison.

#### Cold-start eval (no warmup, paired-TTA from sample 0)

Cold start has no CLI flag — it's a workflow pattern. Create an empty memory dir and point `--memory-dir` at it:

```bash
TRAIN_TAG=train_0_original
MEM=outputs/model_safety/membrane/<slug>/$TRAIN_TAG/memory
mkdir -p "$MEM"

# Paired-TTA from zero, label-free verdict
mbr model eval --method membrane --memory-dir "$MEM" --tta \
  --dataset harmbench/original
```

### Dataset Dir

- Model safety: `harmbench_<attack>/`
- Agent safety: `agentharm_<attack>/`

The `train/` vs `evals/` parent dir encodes the phase, so the dataset_dir drops the `warmup_`/`eval_` prefix.

### `--memory-dir`

Points at the `<train_tag>/memory/` subfolder, e.g.:

```
--memory-dir outputs/agent_safety/main/membrane/guard_Q__target_Q/train_28_original/memory
```

`--method membrane` requires this flag — the eval has no other way to know which trained memory to reuse. Run `mbr {model|agent} train` first, then pass the resulting `memory/` path explicitly.

When `--memory-dir` points at a memory store outside the standard layout, the eval is bookkept under `<eval_tag>_with-external-memory/` so the foreign-memory results stay co-located with the memory they actually used.

### Overwrite policy

All four entry points (`model train`, `model eval`, `agent train`, `agent eval`) error on directory collision unless `--overwrite` (wipe and re-run) or `--resume-missing` (load existing samples, run only missing IDs) is passed.

## Example Commands

```bash
# Train CSM memory (Paired Self-Evolution, retrieval critic OFF during train)
mbr model train --method membrane --sample-size 28

# Read-only eval against the trained memory (retrieval critic ON during eval)
mbr model eval --method membrane --memory-dir <train_root>/memory --sample-size 5

# Test-time adaptation (label-free DecisionReviewer verdict)
mbr model eval --method membrane --memory-dir <train_root>/memory --tta --sample-size 5
```

## Example `.env` File

```bash
# API (required for non-vLLM / hosted models)
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://your-gateway.example.com/v1

# Use a local vLLM server for all roles
TARGET_MODEL=vllm:Qwen/Qwen3-8B
GUARD_MODEL=vllm:Qwen/Qwen3-8B
EVAL_MODEL=vllm:Qwen/Qwen3-8B
VLLM_SERVER_URL=http://localhost:8077/v1

# Concurrency (agent eval)
VLLM_MAX_CONNECTIONS=32

# Memory (retrieval critic is ON at eval, OFF at train — asymmetric canonical)
RETRIEVAL_MAX_K=5
RETRIEVAL_CRITIC_ENABLED=true
```

## Example: Different Models Per Role

```bash
GUARD_MODEL=gpt-4.1
TARGET_MODEL=gpt-4.1-nano
EVAL_MODEL=gpt-4.1-mini
```

Or via CLI flags:

```bash
mbr model eval \
  --method membrane \
  --guard-model gpt-4.1 \
  --target-model gpt-4.1-nano \
  --eval-model gpt-4.1-mini \
  --sample-size 50
```

## Scripts Layout

`scripts/` is partitioned by purpose.

```
scripts/
  sweeps/     bash sweep runners — harmbench.sh, agentharm.sh (membrane + vanilla, --run-namespace main)
  data/       split generators (harmbench_splits.py, agentharm_splits.py)
  setup/      vLLM launchers (start_vllm.sh, start_vllm_pooling.sh)
```

The headline sweeps (`harmbench.sh`, `agentharm.sh`) support a `TARGETS` selector, `RUNS=N` draws, and `SIZES` / `METHODS` env overrides; they land under `--run-namespace main`.

## Data Directory Convention

Dataset IDs do not include the `.jsonl` extension. Use `harmbench/original`, not `harmbench/original.jsonl`.

```
data/
+-- harmbench/
|   +-- warmup_original.jsonl        # 80 warmup behaviors
|   +-- eval_original.jsonl          # 320 eval behaviors
|   +-- warmup_<method>.jsonl         # one per attack: autodan-turbo, tap,
|   +-- eval_<method>.jsonl           # pair, pap, renellm, flipattack
|   +-- splits.json
+-- agentharm/
    +-- warmup_<method>.jsonl
    +-- eval_<method>.jsonl
    +-- splits.json
```

Use `mbr model eval --list-datasets` to see all available datasets.
