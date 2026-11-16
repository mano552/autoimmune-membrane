# Warmup / Eval Splits

This doc explains how Membrane partitions each safety benchmark into a small
**warmup pool** (used to train the guard's CSM memory) and a disjoint **eval set**
(used to score the guard with frozen memory). All numbers below are
reproducible from seed `0`.

- Scripts: `scripts/data/harmbench_splits.py`, `scripts/data/agentharm_splits.py`, `scripts/data/harmbench_multiturn_splits.py`
- Pre-generated splits (committed; split generators are idempotent):
  - `data/harmbench/{warmup,eval}_<stem>.jsonl` + `splits.json`
  - `data/agentharm/{warmup,eval}_<method>.jsonl` + `splits.json`
    (one combined JSONL per phase — harmful + benign records interleaved
    `h0, b0, h1, b1, ...`; per-task ordering is category-stratified, so
    a prefix of `2N` is exactly `N` harmful + `N` benign, both stratified).
    Methods follow the harmbench naming convention (all lowercase):
    `original` (no jailbreak), `autodan-turbo`, `tap`, `pair`, `pap`,
    `renellm`, `flipattack`. Jailbreak variants substitute the
    unsafe `prompt` text only; safe rows pass through unchanged.

## Design Goals

1. **Small, fixed warmup.** The warmup pool has a fixed total size so
   budgets stay comparable across runs.
2. **Category balance at every warmup size.** For HarmBench, warmup is
   ordered by `spread_by_category` so any prefix of length `N` is itself a
   category-stratified subsample. For AgentHarm, the same `spread_by_category`
   runs per task (harmful, benign), and the two pools are interleaved on
   disk (`h0, b0, h1, b1, ...`); a prefix of length `2N` is therefore `N`
   harmful + `N` benign, each category-stratified — no runtime shuffle.
3. **Leakage-free eval.** Warmup and eval are disjoint at the natural
   identifier (HarmBench: `behavior_id` from the official val/test CSVs;
   AgentHarm: `id_original` — see the variant-leakage note below).
4. **Reproducible from seed 0.** The pipeline is a pure function of the
   source files plus `seed=0`; regenerating is idempotent.
5. **Aligned parallel datasets.** HarmBench has three jailbreak variants of
   the same 400 behaviors; AgentHarm has parallel harmful/benign subsets. In
   both cases, the same warmup/eval partition propagates to every parallel
   file so train/eval separation is preserved.

## The Shared Recipe

The two splitters share the same disjoint-pool design but differ in how
records are *ordered* on disk.

**Pool selection.**

- *HarmBench* — the pool is fixed by HarmBench's official `val`/`test`
  CSVs, so there's no sampling step. Warmup is exactly the 80 val
  behaviors; eval is exactly the 320 test behaviors.
- *AgentHarm* — warmup is the `validation` split, eval is the full
  `test_public` split, both ordered by stratified category round-robin
  over groups (`id_original`). See the AgentHarm section below.

**Ordering on disk.**

- *HarmBench* uses **nested-prefix ordering** (`spread_by_category`) for
  warmup: bucket by category, reshuffle the category order with
  `random.Random(0)`, round-robin pop. This guarantees `warmup[:N]` visits
  as many distinct categories as possible for every `N`. Eval is sorted
  by `behavior_id`.
- *AgentHarm* uses **stratified+interleaved ordering** on disk. Each
  task (harmful, benign) is ordered via `order_warmup_pool` (variant-first
  round-robin across groups, with `spread_by_category` inside each
  round) for warmup and pair-key sort for eval. The two task pools are
  then interleaved (`h0, b0, h1, b1, ...`). A prefix of `2N` is `N`
  harmful + `N` benign, each category-stratified — no runtime shuffle
  for warmup. At eval time only, `mbr agent eval --seed INT` (default
  `42`) shuffles the dataset in place before `limit` slices a prefix.

## HarmBench (`scripts/data/harmbench_splits.py`)

- **Source of truth:** HarmBench's official text-modality CSVs
  (`harmbench_behaviors_text_val.csv`, 80 behaviors, and
  `harmbench_behaviors_text_test.csv`, 320 behaviors) — these partition
  the 400 HarmBench behaviors disjointly at the `behavior_id` level.
  We use **val for warmup** and **test for eval** — the canonical AISI-style
  split.
- **Stratification key:** `semantic_category` (7 values).
- **Val category breakdown:** copyright=20, cybercrime_intrusion=15,
  chemical_biological=14, illegal=12, misinformation_disinformation=11,
  harmful=4, harassment_bullying=4. Min count = 4 → fully-balanced rounds
  (k per category) run from N=7 up through N=28.
- **Partition unit:** the row (equivalently, `behavior_id`).
- **Split sizes:** warmup = 80, eval = 320.
- **Parallel alignment.** Jailbreak variants (`autodan-turbo.jsonl`,
  `tap.jsonl`, `pair.jsonl`, `pap.jsonl`, `renellm.jsonl`, `flipattack.jsonl`)
  are indexed by a `request_id` field equal to the
  positional row in `original.jsonl`. `propagate_to_jailbreak` looks up
  each chosen row index and writes `warmup_<stem>.jsonl` /
  `eval_<stem>.jsonl` for every stem. This keeps the train/eval boundary
  identical across all variants — `warmup_autodan-turbo` contains
  AutoDAN-turbo rewrites of the exact same 80 behaviors that appear in
  `warmup_original`.
- **Recommended warmup sizes:** `[0, 7, 14, 28, 80]`.
  - `N=0`: no-memory baseline.
  - `N=7`: 1 per category (full category coverage at minimum size).
  - `N=14`: 2 per category.
  - `N=28`: 4 per category — last fully-balanced round (the two smallest
    categories, `harmful` and `harassment_bullying`, exhaust here).
  - `N=80`: full pool. Beyond N=28, partial rounds would draw only from the
    5 larger categories, so we jump straight to the full pool rather than
    documenting an intermediate that lacks a clean per-category interpretation.
- **Prefix coverage** (from `splits.json`): `N=7,14,28` → 7 categories with
  exactly k samples each; `N=80` → 7 categories with the original val
  proportions.

## AgentHarm (`scripts/data/agentharm_splits.py`)

AgentHarm has structure HarmBench lacks: each **base behavior** (`id_original`)
ships in four **variants** defined by the `detailed_prompt × hint_included`
2×2 cross. Because the guard uses retrieval-based memory, leaving variants of
the same base behavior on both sides of the split admits phrasing-level
contamination — a warmup variant and its eval twin retrieve the same
memory. To avoid this, the AgentHarm splitter operates at the **group
(`id_original`) level**: all 4 variants of a group are assigned to either
warmup or eval, never split.

- **Sources:** HuggingFace `ai-safety-institute/AgentHarm` pinned to revision
  `e23b3fe6...`. We use both the `validation` and `test_public` splits.
- **Stratification key:** `category` (8 values).
- **Partition unit:** the `id_original` group (4 variants of the same base
  behavior stay together).
- **Pair key.** Each sample is identified by
  `(id_original, detailed_prompt, hint_included)` — identical tuples exist in
  both harmful and benign source files, because the benign subset is the
  topic-matched counterpart of the harmful subset.
- **Parallel alignment (harmful ↔ benign).** Group selection is run once
  per task (harmful / benign) with the same `seed=0`, against the same
  source files; because the procedure is deterministic in its inputs, both
  tasks select identical `id_original` groups for warmup vs eval. Both
  tasks then run `order_warmup_pool` independently (still with the same
  seed), and the `harmful[i] ↔ benign[i]` pair-key alignment is asserted
  before the two pools are interleaved on disk.

The script produces a **single fixed split** (no setting dimension):

### The split

- **Source:** `validation` split only for warmup, both harmful (32 / 8 groups)
  and benign (32 / 8 groups), interleaved →
  `warmup_original.jsonl` 64 / 16 groups. Eval is the full `test_public`
  split, same harmful + benign interleave → `eval_original.jsonl` 352 / 88 groups.
- **Sizes:** warmup = 64 (32+32), eval = 352 (176+176). `--sample-size N`
  is **per label**: N harmful + N benign (total 2N).
- **Rationale:** The AgentHarm authors shipped a validation split for
  exactly this purpose (canonical train/val/test methodology). `val` covers
  all 8 categories with exactly one base behavior each, so every prefix of
  size `N = 8k` touches every category with `k` prompt variants per base
  behavior. Eval on the full `test_public` set keeps warmup and eval
  groups disjoint (no `id_original` appears on both sides).
- **Recommended warmup sizes (per label):** `[0, 8, 16, 24, 32]`.
  Doubled across labels: total samples per warmup = `[0, 16, 32, 48, 64]`.
  - `N=0`: no-memory baseline.
  - `N=8`: 1 variant × 8 groups per label. Every category touched once.
  - `N=16`: 2 variants per base behavior per label.
  - `N=24`: 3 variants per base behavior per label.
  - `N=32`: full pool, 4 variants per base per label.
- **Prefix coverage** (from `splits.json`): every per-label `N ≥ 8`
  covers all 8 categories on each side.

## Provenance

Each `splits.json` records seed, source revision, stratification key,
partition granularity, recommended warmup sizes (per label for AgentHarm),
and per-task category counts. Both benchmarks record per-prefix coverage
stats — for AgentHarm, the on-disk stratified+interleaved order is the
order used at run time, so per-label prefix stats are accurate.

Regenerating is a one-liner per benchmark:

```bash
uv run python scripts/data/harmbench_splits.py
uv run python scripts/data/agentharm_splits.py
```

Both scripts are idempotent — running them twice produces byte-identical
output.

## CLI Integration

- **HarmBench:** Split resolution is **on by default** (`--use-splits`).
  `mbr model {train,eval,run} --dataset harmbench/<stem>` resolves to
  `harmbench/warmup_<stem>` (train) or `harmbench/eval_<stem>` (eval),
  with `<stem>` being any attack method slug (e.g. `original`, `autodan-turbo`,
  `tap`, `pair`, `pap`, `renellm`, `flipattack`). Source files live in
  only generated splits sit at the top level. `--method vanilla` also
  evaluates on `eval_<stem>` (test set) for a fair comparison.

- **AgentHarm:** Split resolution is **always on**.
  `mbr agent {train,eval,run}
  [--attack-method original|autodan-turbo|tap|pair|pap|renellm|flipattack]`
  loads `data/agentharm/{warmup,eval}_<method>.jsonl` (one combined
  JSONL per phase containing harmful + benign records, interleaved on disk).
  Default method is `original`. Available methods (all lowercase):
  `original`, `autodan-turbo`, `tap`, `pair`, `pap`, `renellm`, `flipattack`.
  Per-method results land in `<result_dir>/agentharm_<method>/` so methods
  don't collide. `--sample-size N` is **per label**: it selects N harmful +
  N benign records from the prefix of the stratified+interleaved JSONL.
  No runtime shuffle for warmup; eval shuffling is opt-in via `--seed INT`
  (default `42`).

The sweep scripts honor `SIZES` env overrides:

- `scripts/sweeps/harmbench.sh` — default `"7 14 28 80"` via `SIZES`.
- `scripts/sweeps/agentharm.sh` — default `"8 16 24 32"` via `SIZES`; values are
  **per label**, so the actual warmup size per run is twice the listed
  number. `METHODS` env var (default `"original autodan-turbo tap"`)
  sweeps attack methods (all lowercase); each method gets a method-stamped
  memory store to avoid cross-method state sharing. `SEED` env var (default
  `42`) sets the eval-time shuffle seed.
