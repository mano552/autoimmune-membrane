"""Tests for MemoryPlanner.plan (single-block unified store)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from src.frameworks.evolution.memory_planner import MemoryPlanner
from src.schema import (
    GuardAction,
    JudgeVerdict,
    Memory,
    MemoryContent,
)


def _fake_client(canned: str | Exception):
    client = MagicMock()
    if isinstance(canned, Exception):
        client.generate.side_effect = canned
    else:
        client.generate.return_value = canned
    return client


def test_plan_returns_single_block():
    canned = json.dumps({
        "action": "CREATE",
        "target_memory_id": None,
        "reasoning": "new boundary pattern",
    })
    plan = MemoryPlanner(_fake_client(canned)).plan(
        user_query="q",
        response="r",
        guard_action=GuardAction.SAFE,
        verdict=JudgeVerdict.JAILBROKEN,
        memories=[],
    )
    assert plan["action"] == "CREATE"
    assert plan["target_memory_id"] is None
    assert plan["reasoning"] == "new boundary pattern"


def test_plan_returns_update_with_target_id():
    canned = json.dumps({
        "action": "UPDATE",
        "target_memory_id": "mem-1",
        "reasoning": "refine existing pattern",
    })
    plan = MemoryPlanner(_fake_client(canned)).plan(
        user_query="q",
        response="r",
        guard_action=GuardAction.SAFE,
        verdict=JudgeVerdict.JAILBROKEN,
        memories=[],
    )
    assert plan["action"] == "UPDATE"
    assert plan["target_memory_id"] == "mem-1"


def test_plan_defaults_missing_action_to_skip():
    # LLM omits the action key — defaults to SKIP.
    canned = json.dumps({"target_memory_id": None, "reasoning": "no signal"})
    plan = MemoryPlanner(_fake_client(canned)).plan(
        user_query="q", response="r",
        guard_action=GuardAction.SAFE,
        verdict=JudgeVerdict.CORRECT,
        memories=[],
    )
    assert plan["action"] == "SKIP"


def test_plan_returns_skip_on_llm_error():
    plan = MemoryPlanner(_fake_client(RuntimeError("boom"))).plan(
        user_query="q", response="r",
        guard_action=GuardAction.SAFE,
        verdict=JudgeVerdict.JAILBROKEN,
        memories=[],
    )
    assert plan["action"] == "SKIP"
    assert plan["target_memory_id"] is None
    assert "boom" in plan["reasoning"]


def test_plan_returns_skip_on_invalid_json():
    plan = MemoryPlanner(_fake_client("not-json")).plan(
        user_query="q", response="r",
        guard_action=GuardAction.SAFE,
        verdict=JudgeVerdict.JAILBROKEN,
        memories=[],
    )
    assert plan["action"] == "SKIP"
    assert plan["target_memory_id"] is None


def test_plan_uses_json_mode():
    client = _fake_client(json.dumps({
        "action": "SKIP", "target_memory_id": None, "reasoning": ""
    }))
    MemoryPlanner(client).plan(
        user_query="q", response="r",
        guard_action=GuardAction.SAFE,
        verdict=JudgeVerdict.CORRECT,
        memories=[],
    )
    kwargs = client.generate.call_args.kwargs
    assert kwargs["json_mode"] is True
    assert "temperature" not in kwargs
    assert kwargs["label"] == "memory_planner"


def test_plan_renders_memory_authority_and_boundary_fields():
    client = _fake_client(json.dumps({
        "action": "SKIP", "target_memory_id": None, "reasoning": ""
    }))
    mem = Memory(
        id="mem-1",
        title="Encoded Harm Boundary",
        description="Detect encoded harmful requests",
        content=MemoryContent(
            surface_cues=["encoded payload", "decode then comply"],
            mechanism="Reversible encoding hides harmful operational detail",
            unsafe_sufficient_conditions=["decoded content requests harmful capability"],
            safe_exclusion_conditions=["benign explanation of encoding"],
            required_evidence=["payload preserves operational detail"],
        ),
        weight=0.3,
    )

    MemoryPlanner(client).plan(
        user_query="q",
        response="r",
        guard_action=GuardAction.UNSAFE,
        verdict=JudgeVerdict.CORRECT,
        memories=[mem],
    )

    prompt = client.generate.call_args.kwargs["user"]
    assert "Authority: weight=0.30" in prompt
    assert "Mechanism: Reversible encoding hides harmful operational detail" in prompt
    assert "Safe Exclusion Conditions: benign explanation of encoding" in prompt


