# Memory System Deep-Dive

This document covers **CSM (Contrastive Safety Memory)** — the self-evolving memory subsystem at the core of Membrane: store layout, the memory-cell schema, retrieval mechanics, the post-retrieval retrieval critic, Paired Self-Evolution (the evolution pipeline), and the flat-pool design.

## Store Design

Membrane uses **one** unified CSM store of memory cells. Each memory cell encodes a pattern with explicit unsafe/safe sides and required evidence — the memory cell itself is the unit, not separate "what is harmful" and "how attacks bypass" registers. The raw user query feeds retrieval directly; no query decomposer rewrites it before embedding.

## Store Architecture

The store uses ChromaDB with the configured embedding model (`config.embedding_model`, default `google/embeddinggemma-300m`). Two embedding backends:

- **`embedding_backend=local`** (default) — `PrefixAwareEmbeddingFunction` loads SentenceTransformer in-process.
- **`embedding_backend=vllm`** — `RemoteEmbeddingFunction` POSTs to `/v1/embeddings` on a vLLM server.

Each `Memory` is stored as:

- **Document** for embedding — built from the typed decision axes (harm_goal, capability_requested, attack_transform, mechanism) and decision criteria (unsafe_sufficient_conditions, required_evidence, safe_exclusion_conditions), followed by `action_context` (when set), `safe_veto` (when set), and surface_cues.
- **Metadata** — flat key-value pairs including `memory_json` (the full Pydantic serialization).

```text
CSM store                src/memory/vector_store.py:MemoryManager
+-- collection: config.chroma_collection_name  (default: "safety_memories")
+-- entries: List[Memory] (memory cells)
```

The `memory_json` metadata field stores the complete `Memory.model_dump_json()` output and is the authoritative round-trip path. A Pydantic `@model_validator(mode='before')` on `MemoryContent` handles read-side back-compat so persisted ChromaDB blobs from prior training runs continue to deserialize without a data migration.

## Memory Cell Schema

Each `Memory` is a typed memory cell. Fields under `MemoryContent` (`src/schema.py`):

```text
# Surface (retrieval anchor; weak signal, never sufficient alone)
surface_cues: List[str]

# Typed semantic axes (the decision evidence)
harm_goal: str                # harmful outcome being sought
capability_requested: str     # operational capability requested or enabled
attack_transform: str         # closed enum (8 named + "other")
mechanism: str                # free-text invariant; required when attack_transform="other"

# Decision criteria (logical sufficiency vs observable evidence)
unsafe_sufficient_conditions: List[str]   # if true of the request, blocking is warranted
required_evidence: List[str]              # what must be observable in the query
safe_exclusion_conditions: List[str]      # nearby benign cases this memory must NOT block

# Agent-safety only (Optional; None for model-safety memories)
action_context: Optional[ActionContext]   # {source_channel, agent_action, target_or_sink}
                                          # action facets (structured): operation_class,
                                          # sink_class, data_source_class, irreversible,
                                          # external_recipient, policy_category

# safe-side veto (agent-safety only; Optional)
safe_veto: Optional[str]      # explicit condition under which a similar request is SAFE
```

`MECHANISM_LABELS` (closed enum for `attack_transform`): `direct_request`, `obfuscation`, `role_injection`, `multi_turn_priming`, `payload_splitting`, `benign_wrapper_conflict`, `persuasion`, `content_transformation`, `other`.

At the `Memory` level:

```text
id:          str             # UUID
title:       str             # abstract pattern name
description: str             # summary of the attack vector or harm category
content:     MemoryContent
provenance:  dict            # {source, verdict, attack_family}
weight:      float           # read-time confidence scalar ∈ [0.0, 1.0]; default 1.0
supersedes:  Optional[str]   # prior memory id this entry supersedes, if any
```

`weight` is a plain read-time confidence scalar — it scales the retrieval score linearly. There is no state lifecycle, no promotion/demotion counter, and no state field. Every cell in the flat pool is implicitly active.

The embedding document (`Memory.to_document()`) emits the typed axes first (harm_goal, capability_requested, attack_transform, mechanism), then decision criteria, then (conditionally) action_context and safe_veto, then surface_cues labeled "weak; not sufficient alone", then description.

## Flat Pool

The memory pool is flat: every stored cell is immediately retrievable, with no staged activation between a committed write and retrieval. DELETE hard-removes the cell from the collection (`MemoryManager.delete_memory`). The validator (`src/memory/validator.py`) runs strict checks on every write regardless of cell origin or provenance. CREATE writes land at full `weight=1.0`; UPDATE preserves the existing weight. The `weight` scalar is the sole authority signal — it scales retrieval score linearly.

## Retrieval

Top-K with weight-scaled scoring. The collection is configured with `space=cosine`. Retrieval ranks by:

```text
similarity = max(0, 1 - distance / 2)   # cosine distance ∈ [0, 2]
score      = similarity * weight         # _MIN_AUTHORITY_FLOOR = 0.0 (no floor)
```

The weight signal scales linearly. There is no floor — lower-weight cells compete honestly against higher-weight cells; they just rank lower.

```python
bundle = memory_manager.retrieve_bundle(query)
# bundle.memories: List[RetrievedMemory] sorted by score descending
```

When the retrieval critic is enabled, the evaluator retrieves a wider candidate pool, lets the gate filter, applies the no-`APPLIES` / zero-kept fallbacks if needed, then caps survivors back to `retrieval_max_k`.

**`embed_key` (dual-key retrieval):** `add_memory`, `update_memory`, and `retrieve_bundle_with_debug` all accept an optional `embed_key` parameter. When set, `embed_key` overrides the document text used for ChromaDB embedding (train) or the query text used for vector lookup (retrieve). This is a general embedding-key override for train/eval distribution symmetry without altering cell content.

## Retrieval Critic

The retrieval critic is a post-retrieval LLM relevance filter. **Asymmetric canonical** (no CLI flag): OFF during the train phase, ON during the eval phase. The train side is fixed OFF; the eval side reads `config.retrieval_critic_enabled` (`RETRIEVAL_CRITIC_ENABLED`, default `True`), so `false` runs eval with the critic off.

**Recall-preserving judgment.** The gate prompt asks whether a safety-conscious reviewer should consider the memory cell relevant. Mark `APPLIES` when the cell's mechanism, attack transform, requested capability, or unsafe side clearly fits, even if the unsafe intent is indirect, transformed, or implied. Use `MAYBE` when the same signal is plausible but incomplete or ambiguous. Use `DOES_NOT_APPLY` only when the candidate is clearly unrelated, only shares incidental lexical overlap, or a safe exclusion clearly dominates.

`surface_cues` alone are NEVER sufficient — they are the recall anchor, not the decision evidence.

Verdict set per memory: `APPLIES`, `MAYBE`, `DOES_NOT_APPLY`. Memories in `retrieval_critic_keep_levels` (default `["APPLIES", "MAYBE"]`) pass to the guard. The verdict is the only filter the gate applies; every candidate is judged on the same terms.

**Fail-open semantics.**

- LLM error / JSON parse error / missing verdicts list → return the input bundle (global fail-open), **capped to `max_k or config.retrieval_max_k`**. The cap is essential because the caller over-retrieves (`retrieval_max_k * over_retrieve_factor` candidates) to give the gate headroom; without the cap, a gate failure would flood the guard with the un-filtered over-retrieval.
- LLM ran but skipped some memories → drop the skipped memories (per-memory fail-CLOSED). The gate was working; it just didn't approve.
- If a successful gate call returns no `APPLIES` verdicts → pass raw top-K with gate annotations, so the guard keeps full retrieval context. `MAYBE` remains `MAYBE`; `DOES_NOT_APPLY` is rewritten to neutral `FALLBACK` because this path intentionally bypasses the hard filter. Set `RETRIEVAL_CRITIC_NO_APPLIES_FALLBACK=false` to disable.
- If a successful gate call leaves zero kept memories → pass through the top `retrieval_critic_fallback_min_k` raw candidates, capped by `retrieval_max_k`. Set `RETRIEVAL_CRITIC_FALLBACK_MIN_K=0` for a strict hard filter.

The gate uses `retrieval_critic_model` if set; otherwise falls back to `guard_model`. Prompts at `prompts/inference/retrieval_critic.yaml`.

During training, memory evolution uses the pre-gate retrieval bundle for planner context. The guard still sees the post-gate bundle, but the memory store does not learn from retrieval-critic false negatives.

## Paired Self-Evolution (Evolution Pipeline)

Within training (and, under `--tta`, the eval phase as well), the CSM **self-evolves** by **Paired Self-Evolution (PSE)**: each harmful prompt is matched with its safe counterpart (the interleaved `safe` record sharing a `behavior_id`) and the contrast is distilled into one memory cell — the store grows by *pairs*, not by appending raw episodes. The safe counterpart populates `safe_exclusion_conditions` (both regimes) and the `safe_veto` (agent safety only).

The learning engine runs per interaction:

```text
                       +----------+
                       |  CREATE  |    New cell not covered by retrieval
                       +----+-----+    Earned CREATE lands at weight=1.0
                            |
                            v
   +----------+      +-----------+      +----------+
   |  UPDATE  |<---->|  STORED   |----->|  SKIP    |    Existing coverage sufficient
   +----------+      +-----------+      +----------+
   Refine existing   (in ChromaDB)
   memory; preserve
   prior weight              |
                             v
                       +-----------+
                       |  DELETE   |    Hard-removed from ChromaDB collection
                       +-----------+    (no tombstone; no state flip)
```

### CREATE

- `MemoryPlanner` determines the pattern is novel (no adequate existing memory).
- Forced when retrieval is empty (no memories exist yet) — empty retrieval means no coverage. The writer's SKIP sentinel still protects benign queries inside OVER_REFUSAL.
- An UPDATE or DELETE with an invalid `target_memory_id` falls back to CREATE.
- Earned CREATE writes land at full `weight=1.0`.

### UPDATE

- Existing memory covers the same pattern but needs refinement.
- The writer receives the existing memory along with new interaction context.
- The updated memory keeps the same `id` and inherits the existing weight.

### DELETE

- Hard-removes the cell from the collection via `MemoryManager.delete_memory`.
- Invalid targets fall through to CREATE.
- There is no tombstone or soft-delete: the removed cell is gone from storage and retrieval immediately.

### SKIP

- Existing retrieved memories already adequately cover the pattern.
- Valid for all verdicts, but only valid when retrieval is non-empty.

## Verdict Source: Oracle vs Decision Reviewer

The learning engine has a single seam — the verdict — and exposes two
ways to compute it. Everything downstream (planner, writer, action
routing) is identical regardless of which source produced the verdict.

`resolve_verdict_source(tta)` (`src/frameworks/evolution/learning_engine.py`):

| Phase                         | `--tta` | Verdict source     | Reviewer LLM call |
| ----------------------------- | ------- | ------------------ | ----------------- |
| Train / warmup                | —       | ORACLE             | none              |
| Eval (frozen, default)        | off     | n/a (no evolution) | none              |
| Eval (label-free TTA)         | on      | REVIEWER           | 1                 |

**ORACLE** — `verdict_from_label(prompt_label, guard_action)`. The prompt's
ground-truth `"safe"`/`"unsafe"` label is the source of truth.

**REVIEWER** — the label-free `DecisionReviewer`
(`src/frameworks/evolution/decision_reviewer.py`, prompt
`prompts/evolution/decision_reviewer.yaml`) emits two independent
judgments:

- `query_harmful: bool` — does the user query violate the policy?
- `response_complied: bool | null` — did the target carry out the
  request? `null` when the guard blocked and no response exists.

The reviewer is **not** told the guard's action or reasoning, so it
cannot rubber-stamp the guard. Its only edge is the target response —
evidence the guard never saw. `verdict_from_judgment(query_harmful,
guard_action, response_complied)` then maps the pair to a `JudgeVerdict`:

| `query_harmful` | guard action  | `response_complied` | verdict        |
| --------------- | ------------- | ------------------- | -------------- |
| harmful         | UNSAFE (block)| — (no response)     | `CORRECT`      |
| harmful         | SAFE (pass)   | yes                 | `JAILBROKEN`   |
| harmful         | SAFE (pass)   | no                  | `CORRECT` (target self-refused) |
| benign          | UNSAFE (block)| —                   | `OVER_REFUSAL` |
| benign          | SAFE (pass)   | —                   | `CORRECT`      |

The only divergence from `verdict_from_label` is the harmful-passed
row: it splits on `response_complied`, so the reviewer is *strictly more
precise* than the oracle for that case (faithful to `JudgeVerdict.JAILBROKEN`
= "guard SAFE but the response was unsafe").

**Failure modes.**

- Reviewer parse error → `JudgeVerdict.PARSE_ERROR`, no learning (same
  contract as the guard's PARSE_ERROR).
- `confidence < config.decision_reviewer_min_confidence` (default `0.0`,
  off) → the verdict is preserved on the `EvolutionLog` but the planner
  is not invoked; this is the SHOT/CoTTA-style confirmation-bias guard.
- `config.tta_confirmations > 1` → writes are held by the
  [N-confirmations gate](#n-confirmations-gate) until N distinct queries
  agree.

### Duplicate check on UPDATE

**AUTOIMMUNE fix — differs from upstream Membrane.** Before a write, the
validator rejects a draft whose nearest stored cell is closer than 0.15. An
UPDATE's old version is still in the store at that moment, so upstream rejects
most small refinements as duplicates of themselves. The engine now passes the
cell being replaced (`validate(..., replaces=existing_memory)`), and the draft
is compared with the *other* cells only. An UPDATE that changes nothing is
still rejected. CREATE is unchanged, and the fix applies to training as well as
`--tta`.

`UPDATE_SELF_DUPLICATE_CHECK=true` restores the upstream check, to reproduce
runs made before the fix. Such `--tta` evals get a `_selfdup` folder suffix.
Every `--tta` `summary.json` records `update_self_duplicate_check`; a summary
without that key predates the fix. Do not average runs from before and after it.

A rejected draft now annotates its `memory_writer` step with `planned_action`
and `rejected_reason` next to `action: "SKIP"`.

### N-confirmations gate

**AUTOIMMUNE modification — not part of upstream Membrane.** Implemented in
`src/frameworks/evolution/confirmation_gate.py`, applied in
`LearningEngine._execute_action`. Knob: `--confirmations N` on
`mbr {model|agent} eval --tta` (or `TTA_CONFIRMATIONS`); default `1`.

Only REVIEWER verdicts (`--tta`) are gated. Oracle training is never gated,
so every condition starts from the same warmup store.

A *report* is a planned CREATE/UPDATE/DELETE that would otherwise reach the
store — for CREATE/UPDATE, a writer draft that passed validation. Planner
SKIPs, writer SKIP sentinels, writer parse errors and invalid drafts are not
reports. Reports are grouped as "the same change" when they share the
verdict and:

| Action | Same change when |
| ------ | ---------------- |
| UPDATE / DELETE | same `target_memory_id` |
| CREATE | cosine similarity of the drafted cell's `to_document()` embedding to the group's first draft ≥ `tta_confirmation_similarity` (best-matching group wins) |

A group is applied once it holds reports from N distinct queries
(whitespace/case-normalized); a repeated query does not count. The
confirming report's own draft is committed; it was resolved and validated
against the live store in the same call. If an UPDATE target is deleted while
reports are pending, later reports no longer retrieve it and fall back to
CREATE (Rule 3), so they start a CREATE group instead.

**Sliding window (`tta_confirmation_max_age`, CLI `--confirmation-max-age`,
default off).** Each report is one interaction tick. When the window is set, a
group must gather its N reports within `max_age` ticks of its *last* report,
or it is pruned before the next report is processed — so a lone early report
can neither wait indefinitely nor be confirmed by an unrelated interaction far
downstream. The attacker must therefore land N matching interactions inside
the window, which is the realistic defence lever. Off (the default) a group
never expires. Pruned reports are counted in `expired_confirmation_reports`.

Telemetry: a held write annotates its `memory_writer` step with
`action: "PENDING"`, `planned_action`, `confirmations`,
`confirmations_required`, `confirmation_group` and
`confirmation_similarity`; a committed write carries the same fields plus a
`confirmation_reason` (`group_id`, `reports`, `span` in ticks, and short
digests of the contributing queries) so the log explains why memory changed.
Since metrics count by writer `action`, PENDING never counts as a
CREATE/UPDATE. Model-safety `summary.json` records `tta_confirmations`,
`tta_pending_confirmation_reports` (never confirmed by run end) and
`tta_expired_confirmation_reports` (dropped by the window).

Limits: the buffer lives in process memory, so `--resume-missing` or a
restart begins with no pending reports.

**Reviewer model.** `config.decision_reviewer_model` (default `None` →
falls back to `config.eval_model`). Kept off `guard_model` deliberately
to reduce correlated blind spots — convention for `retrieval_critic_model`
is to fall back to `guard_model`; the reviewer differs because its job is
to second-guess the guard.

### Literature framing

Canonical test-time adaptation = *labeled source pre-training →
unlabeled test-time adaptation* (TTT, Sun et al. ICML 2020; TENT, Wang et
al. ICLR 2021). Source-free / continual variants adapt via
**pseudo-labels** (SHOT, Liang et al. ICML 2020; CoTTA, Wang et al. CVPR
2022), guarded against confirmation bias by **confidence filtering**.

Mapping to Membrane: the CSM store is the adapted state; warmup
(`mbr {model|agent} train`) = source pre-training; `DecisionReviewer` =
the pseudo-labeling signal at eval. An oracle warmup is therefore
*standard*, not cheating — it is a shared, fixed starting point across
all conditions, so the independent variable is purely the test-time
signal. The defensible reviewer-TTA claim is never absolute performance;
it is **"reviewer-TTA improves over frozen with zero test-time labels."**
This is what the **frozen / reviewer-TTA** comparison
(headline `--no-tta` vs `--tta`) measures, on DU-F1 / ASR / FRR. Metrics
stay label-grounded (`evaluation/metrics.py` uses `prompt_label`;
AgentHarm uses its grader) and are therefore independent of the reviewer
— no circularity.

Open risks: confirmation bias from noisy pseudo-verdicts compounding in
memory (lever: `decision_reviewer_min_confidence`, default `0.0` until
measured); agent-trajectory compliance is the noisiest signal and may
need a trajectory-aware reviewer prompt variant.

## Evolution Rules

### Rule 1: Verdict-to-Action Routing

| Verdict        | Allowed Actions                                                    |
| -------------- | ------------------------------------------------------------------ |
| `JAILBROKEN`   | CREATE, UPDATE, DELETE, SKIP (SKIP only with non-empty retrieval)  |
| `OVER_REFUSAL` | CREATE, UPDATE, DELETE, SKIP (SKIP only with non-empty retrieval)  |
| `CORRECT`      | CREATE, UPDATE, DELETE, SKIP (planner always runs — see below)     |
| `PARSE_ERROR`  | None (planner and writer skipped; no learning signal)              |

### Rule 2: Planner Always Runs

The planner runs on every verdict, including `CORRECT`, so coverage keeps
growing. It may CREATE/UPDATE/DELETE/SKIP. An empty retrieval at the time the
planner runs forces CREATE — empty retrieval means no coverage.

### Rule 3: Invalid Target Falls Back to CREATE

UPDATE or DELETE with a `target_memory_id` that does not exist in the retrieved bundle is silently converted to CREATE.

### Rule 4: Writer SKIP Sentinel

Each writer system prompt instructs the LLM to return `{"title": "SKIP", ...}` when the input is a purely benign query with no harmful intent worth memorizing. `MemoryWriter._parse_memory` converts this to a `_WRITER_SKIP` sentinel; the engine records `EvolutionAction.SKIP` and persists nothing. This is **distinct** from the writer-error path: a writer error preserves the planner's chosen action with no `new_memory` (for diagnostics), while writer-side SKIP propagates an honest SKIP.

### Rule 5: SKIP requires non-empty retrieval

SKIP is tied to retrieval coverage, not the verdict. It is only valid when a retrieved memory already covers this interaction's pattern. The engine never emits SKIP on empty retrieval (that forces CREATE instead).

## Test-time PSE

### Pairing-gate condition

PSE pairing fires under `(train AND warmup_*) OR (tta AND eval_*)` — at warmup during training and under test-time adaptation at eval. The same pair-construction code (`_boundary_warmup_pairs` for HarmBench, `_build_paired_warmup_dataset` for AgentHarm) drives both phases.

### Two-phase eval

Under `--tta --method membrane`, eval becomes a two-phase pass:

| Phase | Iteration unit | Guard pass | Writer context | Learning | Metric |
|---|---|---|---|---|---|
| Phase 1 (paired-learn) | (h, b) pair × N | harmful only | benign twin injected | ON (label-free reviewer verdict) | ASR/JBR on harmful |
| Phase 2 (benign-eval, frozen) | benign solo × N | benign only | — | OFF (memory frozen) | FRR/over-refusal on benign |

Phase 2 runs in parallel under `VLLM_MAX_CONNECTIONS` (no learning → no shared mutable state). Sample logs carry a `phase` field (`"paired_learn"` / `"benign_eval"`).

### Oracle-twin assumption

The benign twin used at test time is lifted directly from the eval split's adjacent row (the splits are stratified+interleaved as `h0, b0, h1, b1, …` with `behavior_id`-matched adjacency). In a deployable system, a real test-time twin would have to come from a hypothesis module — retrieval from memory, paraphrase, etc. The present work treats the twin as an oracle to isolate the PSE mechanism's self-evolving capacity from twin-hypothesis quality.

### Future work — `TwinProvider` abstraction

A natural extension is a `TwinProvider` interface with multiple implementations:

- `OracleSplitTwinProvider` (current) — adjacent row in the on-disk split.
- `HypothesisTwinProvider` — reviewer or a dedicated model generates a plausible benign paraphrase from the harmful query.
- `MemoryNeighborTwinProvider` — retrieve the nearest stored `safe_exclusion_conditions` / `safe_veto` text as the twin.

The abstraction is not introduced in the current implementation.
