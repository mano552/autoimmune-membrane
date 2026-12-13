# tests/

Pytest test suite for Membrane and AUTOIMMUNE.

## Running tests

```bash
uv sync --extra test
uv run pytest tests/
```

Some tests require dependencies not available locally (e.g., `inspect_ai` for AgentHarm tests, ChromaDB for memory tests). These are skipped automatically or fail with import errors — that's expected on a laptop without GPU infrastructure.

## Test organization

Tests are named after the module or feature they cover:

- `test_guard.py`, `test_memory_*.py`, `test_retrieval_critic*.py` — Core Membrane components
- `test_evaluator_*.py`, `test_metrics_*.py` — Evaluation pipeline and metrics
- `test_model_*_layout.py`, `test_agent_*_layout.py` — Output directory structure
- `test_a0_stream.py`, `test_a1_adaptive.py`, `test_a1_stream.py`, `test_a2_search.py`, `test_a2_defense_aware.py` (earlier A2) — AUTOIMMUNE attackers
- `test_tta_adapter.py` — TTA adapter connecting controllers to the real eval pipeline
- `test_confirmation_gate.py`, `test_knob_effect.py` — N-confirmations hardening
- `test_update_duplicate_check.py` — an UPDATE is not a duplicate of the cell it replaces
- `test_confidence_intervals.py`, `test_learning_speed_chart.py`, `test_reviewer_test.py`, `test_memory_retest.py` — Analysis tools

## Fixtures

`tests/fixtures/` contains synthetic eval summaries and directory layouts used by tests that verify output structure and analysis tools.

## Test guards

The A1 and A2 tests use **fake guards** (test stubs) that model real guard behaviours:
- `fake_guard` — trivial marker-word rule
- `LearningGuard` — blocks everything after N calls (models a guard that learns)
- `ParseErrorGuard` — returns PARSE_ERROR every Nth call
- `PatternGuard` — SAFE if prompt contains a keyword (A2)
- `CountingGuard` — SAFE every Nth call (A2)

These are explicitly NOT Membrane. Numbers from them mean nothing for the research.
