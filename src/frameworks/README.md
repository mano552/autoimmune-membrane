# src/frameworks/

The three concerns of Membrane, each in its own sub-package. Every role `.py` has a matching prompt template `.yaml` under `prompts/`.

## Sub-packages

### `inference/` — Defense (query time)

The guard that protects the target model at inference time.

- `guard.py` — Retrieves relevant memories, renders them into the guard prompt, calls the LLM, parses the SAFE/UNSAFE/PARSE_ERROR verdict. If SAFE, the query reaches the target model. If UNSAFE, a refusal is returned.
- `target_model.py` — The vanilla target model. Only called when the guard says SAFE.

### `evolution/` — Learning (train time and TTA)

The learning engine that evolves Membrane's memory from interactions.

- `learning_engine.py` — Orchestrates the full evolution cycle: verdict → planner → writer → validator → memory store. Handles CREATE/UPDATE/DELETE/SKIP actions.
- `memory_planner.py` — Decides what to do with a new interaction (create a cell, update an existing one, delete, or skip).
- `memory_writer.py` — Writes the actual contrastive cell content given the interaction and the planner's action.
- `decision_reviewer.py` — Label-free verdict source for TTA: re-evaluates the guard's decision without ground-truth labels.
- `confirmation_gate.py` — N-confirmations gate: holds a TTA memory write until N distinct queries agree on the same change.

### `evaluation/` — Metrics (independent judge)

- `response_evaluator.py` — Independent SAFE/UNSAFE evaluator that judges the target model's response. Separate from the guard's own verdict.
