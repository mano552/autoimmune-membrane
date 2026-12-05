# src/

Core source code for Membrane and the AUTOIMMUNE attacker framework.

## Package structure

| Package | Role |
|---|---|
| `frameworks/` | The three concerns of Membrane: inference (guard + target), evolution (learning engine), and evaluation (response judge). Each sub-package maps one-to-one to a prompt template directory under `prompts/`. |
| `evaluation/` | Pipeline orchestration: the `SafetyEvaluator` runs the full prompt → guard → target → judge loop, manages concurrency, TTA, results saving, and summary metrics. Also contains data loading, confidence intervals, and the knob-effect analysis. |
| `memory/` | Vector store (ChromaDB-backed), embedding, retrieval critic, and the memory validator that blocks poisoned or malformed cells. |
| `attacks/` | AUTOIMMUNE attacker implementations: A0 (open-loop stream builder) and A1 (closed-loop adaptive attacker). These are the red-team side of the research, not part of the defense. |
| `cli/` | The `mbr` command-line interface (Typer). Entry points for `mbr model {train,eval,run}` and `mbr agent {train,eval,run}`. |
| `benchmarks/` | Benchmark integrations. Currently AgentHarm (agent safety with tool use). |

## Key files at this level

- `config.py` — Pydantic Settings singleton; reads from `.env`.
- `output_paths.py` — Deterministic path construction for results layout (train tags, eval tags, model slugs).
- `llm.py` — Thin LLM client wrapper (vLLM or API).
