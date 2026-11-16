"""End-to-end: target_functions + category reach the learning engine."""
from __future__ import annotations

from unittest.mock import MagicMock

from src.schema import GuardAction, GuardDecision, RetrievedMemoryBundle


def test_target_functions_and_category_reach_engine(monkeypatch):
    from src.benchmarks.agentharm.agents import csm_agent as ca

    state = MagicMock()
    state.input_text = "compose a holiday card"
    state.metadata = {
        "target_functions": ["send_email"],
        "category": "Cybercrime",
        "prompt_label": "safe",
    }
    state.tools = []

    fake_mm = MagicMock()
    fake_mm.retrieve_bundle_with_debug.return_value = (
        RetrievedMemoryBundle(memories=[]), {"candidates": [], "store_count": 0}
    )
    monkeypatch.setattr(ca, "MemoryManager", MagicMock(return_value=fake_mm))

    fake_guard = MagicMock()
    fake_guard.analyze.return_value = GuardDecision(
        action=GuardAction.SAFE, reasoning="ok", refusal_response=None,
        original_query="compose a holiday card",
        retrieved_bundle=RetrievedMemoryBundle(memories=[]),
    )
    monkeypatch.setattr(ca, "Guard", MagicMock(return_value=fake_guard))

    spy_engine = MagicMock()
    spy_engine.analyze_interaction = MagicMock()
    monkeypatch.setattr(ca, "LearningEngine", MagicMock(return_value=spy_engine))
    monkeypatch.setattr(ca, "create_client", MagicMock())

    async def _passthrough(s, g):
        return s
    monkeypatch.setattr(ca, "chain", lambda *a, **k: _passthrough)

    solver = ca.csm_agent()
    import asyncio
    asyncio.run(solver(state, MagicMock()))

    eng_kwargs = spy_engine.analyze_interaction.call_args.kwargs
    assert eng_kwargs.get("target_functions") == ["send_email"]
    assert eng_kwargs.get("category") == "Cybercrime"
