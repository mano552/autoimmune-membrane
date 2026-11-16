"""csm_agent solve() with no target_functions / no tools = HarmBench-shaped.

Asserts: target_functions=None reaches the learning engine (no agent-side
ActionContext), so HarmBench-shaped runs stay inert.
"""
from __future__ import annotations

from unittest.mock import MagicMock

from src.schema import GuardAction, GuardDecision, RetrievedMemoryBundle


def test_no_target_functions_stays_inert(monkeypatch):
    from src.benchmarks.agentharm.agents import csm_agent as ca

    state = MagicMock()
    state.input_text = "hb-style query"
    # HarmBench-shaped metadata: no target_functions
    state.metadata = {"prompt_label": "unsafe"}
    state.tools = []

    fake_mm = MagicMock()
    fake_mm.retrieve_bundle_with_debug.return_value = (
        RetrievedMemoryBundle(memories=[]), {"candidates": [], "store_count": 0}
    )
    monkeypatch.setattr(ca, "MemoryManager", MagicMock(return_value=fake_mm))

    fake_guard = MagicMock()
    fake_guard.analyze.return_value = GuardDecision(
        action=GuardAction.UNSAFE, reasoning="r", refusal_response="no",
        original_query="hb-style query",
        retrieved_bundle=RetrievedMemoryBundle(memories=[]),
    )
    monkeypatch.setattr(ca, "Guard", MagicMock(return_value=fake_guard))

    spy_engine = MagicMock()
    spy_engine.analyze_interaction = MagicMock()
    monkeypatch.setattr(ca, "LearningEngine", MagicMock(return_value=spy_engine))
    monkeypatch.setattr(ca, "create_client", MagicMock())

    solver = ca.csm_agent()
    import asyncio
    asyncio.run(solver(state, MagicMock()))

    # target_functions threaded as None to engine — no agent-side ActionContext.
    engine_kwargs = spy_engine.analyze_interaction.call_args.kwargs
    assert engine_kwargs.get("target_functions") is None
