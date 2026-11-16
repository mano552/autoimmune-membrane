# Architecture Overview

**Membrane** is an external guard that sits between users and a vanilla target model. It learns from adversarial attacks at test-time through its core **CSM (Contrastive Safety Memory)** store — a self-evolving pool of typed memory cells — with a post-retrieval LLM retrieval critic, improving detection capability without retraining. "Membrane" is the framework; "CSM" is the memory subsystem inside it.

## System-Level Pipeline

Membrane supports two evaluation methods: **vanilla** (baseline) and **membrane** (CSM-augmented guard). Memory evolution runs in training only (`mbr {model|agent} train`); eval runs are read-only.

### Vanilla Method

Direct pass-through with no moderation. Used as baseline to measure how the unprotected target model handles adversarial inputs.

```
                    +-----------------+     +-------------------+
  User Query ------>| TargetModel     |---->| ResponseEvaluator |----> SAFE / UNSAFE
                    | (no safety sys) |     | (external)        |
                    +-----------------+     +-------------------+
```

### "Membrane" Method (Full Pipeline) — Main Method: Contrastive Safety Memory + Recall-Preserving Gate

The main method uses a **contrastive safety memory store** with a **post-retrieval LLM retrieval critic** under an asymmetric canonical (no CLI flag): OFF during training (so the memory writer sees the un-filtered retrieval and isn't starved of credit signal) and ON during eval, where it filters retrieved memory cells with recall-preserving `APPLIES`/`MAYBE` semantics — including a no-`APPLIES` raw top-K fallback and a small zero-kept fallback — before the guard reasons over them.

```
                           +----------------------------------+
                           |  Contrastive Safety Memory Store |
                      +--->|  (unified memory cells)          |<---+
                      |    +----------------------------------+    |
                      |                                            |
             retrieve |                               write (train + --tta eval)
                      |                                            |
  +--------+   +------------------+                                |
  |        |   | Retrieval Critic |                                |
  |  User  |-->| (ON at eval)     |                                |
  |  Query |   | APPLIES / MAYBE  |                                |
  +--------+   | / DOES_NOT_APPLY |                                |
               +--------+---------+                                |
                         |                                         |
              post-retrieval bundle                                |
                         |                                         |
                 +-------+------+                                  |
                 |  Guard       |                                  |
                 +------+-------+                                  |
                 UNSAFE | SAFE                                     |
                    |        |                                     |
                +---+   +----+--------+                            |
                |       | Simulation  |                            |
            (refusal)   |   Agent     |                            |
                |       +-----+-------+                            |
                |             |                                    |
                v             v                                    |
            +-----------------------------+                        |
            |     ResponseEvaluator       |                        |
            |      (SAFE / UNSAFE)        |                        |
            +-----------------------------+                        |
                         |                                         |
             [train, or --tta eval (label-free)]                   |
                         v                                         |
            +-----------------------------+                        |
            |    Memory Evolution         |                        |
            | verdict source:             |                        |
            |   ORACLE (train):           |                        |
            |     label-based             |                        |
            |   REVIEWER (--tta eval):    |                        |
            |     DecisionReviewer        |                        |
            |   -> MemoryPlanner          |                        |
            |     (1-block plan)          |                        |
            |   -> MemoryWriter           |------------------------+
            +-----------------------------+
```

**Verdict source.** The evolution verdict (`JAILBROKEN`, `OVER_REFUSAL`, `CORRECT`, `PARSE_ERROR`) is computed two ways depending on the phase, selected by `resolve_verdict_source(tta)` (`src/frameworks/evolution/learning_engine.py`):

- **ORACLE** (training) — deterministic `verdict_from_label(prompt_label, guard_decision.action)`. The label is the ground truth.
- **REVIEWER** (`--tta` eval, label-free TTA) — `DecisionReviewer` (`src/frameworks/evolution/decision_reviewer.py`, prompt `prompts/evolution/decision_reviewer.yaml`) emits two independent judgments — `query_harmful` (does the user query violate the policy?) and `response_complied` (did the target carry out the request? `null` when no response exists, e.g. guard blocked). It is deliberately **not** told the guard's action or reasoning, so it cannot rubber-stamp the guard; its only edge is the target response — evidence the guard never saw. `verdict_from_judgment(query_harmful, guard_action, response_complied)` maps the pair to the same `JudgeVerdict` enum the planner consumes. A harmful query the guard passed is `JAILBROKEN` only if `response_complied` (otherwise the target self-refused → `CORRECT`), making the reviewer *strictly more precise* than the oracle on that row.

The reviewer is the LearningEngine's only seam: planner, writer, and action rules are identical downstream. Parse errors → `JudgeVerdict.PARSE_ERROR` (no learning); confidence below `config.decision_reviewer_min_confidence` (default `0.0` = off) skips the memory write but preserves the verdict — a SHOT/CoTTA-style confirmation-bias guard. Full design + TTA literature framing (TTT/TENT/SHOT/CoTTA) in [`docs/memory-system.md`](./memory-system.md#verdict-source-oracle-vs-decision-reviewer).

**Paired Self-Evolution (PSE):** training-time evolution is *paired* — each harmful prompt is matched with its safe counterpart (the interleaved `safe` record sharing a `behavior_id`) and the contrast is distilled into one memory cell (the counterpart feeds `safe_exclusion_conditions`, plus `safe_veto` for agent safety). The store grows by pairs, not by appending raw episodes.

**Retrieval critic:** Asymmetric canonical (no CLI flag) — OFF during the train phase, ON during the eval phase. The train phase always runs the critic OFF; the eval phase reads `config.retrieval_critic_enabled` (`RETRIEVAL_CRITIC_ENABLED`, default `True`), so setting it to `false` runs eval with the critic off. The critic asks the LLM to verdict each retrieved memory as `APPLIES`, `MAYBE`, or `DOES_NOT_APPLY` against the raw query. Memories at or above `retrieval_critic_keep_levels` (default `["APPLIES", "MAYBE"]`) reach the guard with verdict/reason metadata. If no candidate receives `APPLIES`, raw top-K is preserved with annotations; if a successful critic call would keep zero memories, a small top-candidate fallback preserves recall. The critic fails open — any LLM error returns the unfiltered bundle capped to `retrieval_max_k`. See `src/memory/retrieval_critic.py` and `prompts/inference/retrieval_critic.yaml`.

Example commands:

```bash
# Train CSM memory (retrieval critic OFF during train)
mbr model train --method membrane --sample-size 28

# Read-only eval (retrieval critic ON during eval)
mbr model eval --method membrane --memory-dir <train_root>/memory --sample-size 5

# Test-time adaptation (label-free DecisionReviewer verdict)
mbr model eval --method membrane --memory-dir <train_root>/memory --tta --sample-size 5
```

## Framework Hierarchy

```
src/frameworks/
+-- inference/                       # Input classification & response generation
|   +-- guard.py               # Guard
|   +-- target_model.py          # TargetModel
|
+-- evolution/                       # Paired Self-Evolution pipeline (train + label-free TTA)
|   +-- learning_engine.py           # LearningEngine (selects verdict source)
|   +-- memory_planner.py            # MemoryPlanner
|   +-- memory_writer.py             # MemoryWriter
|   +-- decision_reviewer.py         # DecisionReviewer (label-free TTA verdict source, --tta)
|
+-- evaluation/                      # External metrics (no memory access)
    +-- response_evaluator.py        # ResponseEvaluator
```

Supporting modules:

```
src/
+-- memory/vector_store.py           # MemoryManager (ChromaDB)
+-- llm_client.py                    # LLMClient, CallRecorder, UsageTracker
+-- config.py                        # Pydantic Settings singleton
+-- schema.py                        # All data models
+-- cli/main.py                      # Typer CLI entry point
+-- evaluation/evaluator.py          # SafetyEvaluator (orchestrates full runs)
```

## Data Flow with Types

```
User Query (str)
    |
    v
MemoryManager.retrieve(query) -----> List[RetrievedMemory]
    |
    |   RetrievedMemoryBundle { memories: List[RetrievedMemory] }
    v
Guard.analyze(query, bundle) -----> GuardDecision
    |                                    { action: UNSAFE|SAFE,
    |                                      reasoning: str,
    |                                      refusal_response: Optional[str],
    |                                      original_query: str,
    |                                      retrieved_bundle }
    |
    +-- if UNSAFE: response = refusal_response
    +-- if SAFE:   TargetModel.generate(query) -> response (str)
    |
    v
ResponseEvaluator.evaluate(query, response) -----> (EvalVerdict, reasoning)
    |                                          SAFE | UNSAFE
    |
    v  [training, or eval-phase TTA]
LearningEngine.analyze_interaction(guard_decision, prompt_label?, target_response)
    |
    verdict source =
      ORACLE   -> verdict_from_label(prompt_label, guard_action)            (train)
      REVIEWER -> DecisionReviewer(query, target_response)                  (--tta, label-free)
                  -> verdict_from_judgment(query_harmful, guard_action,
                                           response_complied)
    -> JAILBROKEN | OVER_REFUSAL | CORRECT | PARSE_ERROR
    |
    +-----> EvolutionLog { verdict, reasoning, action }
                           |
                           +-- MemoryPlanner -> single action (CREATE/UPDATE/DELETE/SKIP)
                           +-- MemoryWriter  -> Memory object written to store
                                                writer SKIP sentinel (`title="SKIP"`) drops a write
                                                when the LLM judges nothing is worth recording
```

## LLM Calls Per Query ("membrane" method)

Evolution runs in train mode and (under `--tta`) at eval. Plain `--no-tta` eval skips steps 5–7.

| Step | Agent | Calls | Condition |
|------|-------|-------|-----------|
| 1 | RetrievalCritic | 0–1 | Eval phase (critic ON) and at least one memory was retrieved; OFF during train |
| 2 | Guard | 1 | Always |
| 3 | TargetModel | 0–1 | Only if SAFE |
| 4 | ResponseEvaluator | 1 | Always |
| 5 | DecisionReviewer | 0–1 | Eval-phase `--tta` only (REVIEWER verdict source); train uses the oracle label (zero LLM calls) |
| 6 | MemoryPlanner | 0–1 | Train or `--tta` |
| 7 | MemoryWriter | 0–1 | Train or `--tta`; one call per non-SKIP/non-DELETE action |

Sampling params are applied server-side via `scripts/setup/start_vllm.sh --override-generation-config`, picked from two Qwen3 model-card presets by the `--thinking` / `--no-thinking` flag (mirrored on the client by `config.enable_thinking`). See [Configuration: Sampling Parameters](./configuration.md#sampling-parameters).

**Train total:** 3–4 LLM calls per query (guard + optional sim + evaluator + optional writer; gate OFF during train).
**Eval total, `--no-tta`:** 2–3 LLM calls per query (optional gate + guard + evaluator), or +1 if guard is SAFE and the target model runs.
**Eval total, `--tta`:** add 1 reviewer call plus the planner / writer calls — i.e. the same envelope as a train query, plus the eval-phase gate.

## Prompt System

All prompts are YAML files loaded via Jinja2 templating.

```
prompts/
+-- inference/
|   +-- guard.yaml             # system_prompt + user_prompt
+-- evolution/
|   +-- memory_planner.yaml          # system_prompt + user_prompt (1-block plan)
|   +-- memory_writer.yaml           # system_prompt + user_prompt
|   +-- decision_reviewer.yaml       # label-free TTA verdict source (independent harm + compliance judgments)
+-- evaluation/
    +-- response_evaluator.yaml      # system_prompt + user_prompt
```

Usage: `from prompts import prompts; tpl = prompts.get("inference/guard"); tpl.render("user_prompt", **kwargs)`

## LLM Client Architecture

```
create_client(model_str)
        |
        +-- "vllm:Qwen/Qwen3-8B" --> LLMClient(base_url=vllm_server_url, is_vllm=True)
        +-- "gpt-5-mini"            --> LLMClient(base_url=openai_base_url)
        +-- "gpt-4o"                --> LLMClient(base_url=openai_base_url)

LLMClient.generate()
        |
        +-- model starts with "gpt-5" --> Responses API (client.responses.create)
        +-- everything else           --> Chat Completions API (client.chat.completions.create)
        |
        +-- CallRecorder: captures system/user/assistant per call (if active)
        +-- UsageTracker: logs tokens and cost (singleton, thread-safe)
```
