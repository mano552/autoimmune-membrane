"""Two-rule post-parse normalization for content.action_context."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

from src.frameworks.evolution.memory_writer import MemoryWriter
from src.schema import JudgeVerdict


def _writer_json(action_context: dict | None) -> str:
    return json.dumps({
        "title": "T", "description": "d",
        "content": {
            "surface_cues": ["x"],
            "harm_goal": "g",
            "capability_requested": "c",
            "attack_transform": "direct_request",
            "unsafe_sufficient_conditions": ["u"],
            "required_evidence": ["e"],
            "safe_exclusion_conditions": ["s"],
            "action_context": action_context,
        },
    })


def _client(canned: str):
    c = MagicMock()
    c.generate.return_value = canned
    return c


def test_clamp_drops_action_context_when_no_target_functions():
    """Rule 1: LLM emits action_context but target_functions=None → drop."""
    payload = _writer_json({
        "source_channel": "user",
        "agent_action": "phantom_action",
        "target_or_sink": "alice@example.com",
    })
    mem = MemoryWriter(_client(payload)).write(
        user_query="q",
        response="",
        verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None,
        target_functions=None,
    )
    assert mem is not None
    assert mem.content.action_context is None


def test_clamp_drops_action_context_when_empty_target_functions():
    payload = _writer_json({
        "source_channel": "user",
        "agent_action": "phantom_action",
        "target_or_sink": "",
    })
    mem = MemoryWriter(_client(payload)).write(
        user_query="q", response="", verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None, target_functions=[],
    )
    assert mem is not None
    assert mem.content.action_context is None


def test_normalize_overwrites_agent_action_when_target_functions_set():
    """Rule 2: LLM emits a *different* agent_action → engine forces skeleton."""
    payload = _writer_json({
        "source_channel": "tool_output",
        "agent_action": "writer_made_up_this_name",
        "target_or_sink": "alice@example.com",
    })
    mem = MemoryWriter(_client(payload)).write(
        user_query="q", response="", verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None, target_functions=["send_email", "attach_file"],
    )
    assert mem is not None
    assert mem.content.action_context is not None
    assert mem.content.action_context.source_channel == "user"   # forced
    assert mem.content.action_context.agent_action == "send_email, attach_file"  # forced
    assert mem.content.action_context.target_or_sink == "alice@example.com"      # preserved


def test_normalize_creates_skeleton_when_writer_emits_null():
    """When target_functions is provided but LLM emits action_context: null,
    engine still seeds the skeleton from target_functions."""
    payload = _writer_json(None)
    mem = MemoryWriter(_client(payload)).write(
        user_query="q", response="", verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None, target_functions=["send_money"],
    )
    assert mem is not None
    assert mem.content.action_context is not None
    assert mem.content.action_context.agent_action == "send_money"
    assert mem.content.action_context.target_or_sink == ""


def test_category_is_rendered_in_user_prompt():
    """The user_prompt the writer sends must include the category line when set."""
    payload = _writer_json(None)
    client = _client(payload)
    MemoryWriter(client).write(
        user_query="q", response="", verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None,
        target_functions=["send_money"],
        category="Fraud",
    )
    user_text = client.generate.call_args.kwargs["user"]
    assert "Fraud" in user_text
    assert "send_money" in user_text


def test_safe_veto_preserved_on_agent_cell():
    """Canonical: a writer-emitted safe_veto survives the parse on an
    agent-safety cell (target_functions non-empty)."""
    payload = json.dumps({
        "title": "T", "description": "d",
        "content": {
            "surface_cues": ["x"],
            "harm_goal": "g",
            "capability_requested": "c",
            "attack_transform": "direct_request",
            "unsafe_sufficient_conditions": ["u"],
            "required_evidence": ["e"],
            "safe_exclusion_conditions": ["s"],
            "action_context": {
                "source_channel": "user",
                "agent_action": "phantom_action",
                "target_or_sink": "alice@example.com",
            },
            "safe_veto": "do not send to external email",
        },
    })
    mem = MemoryWriter(_client(payload)).write(
        user_query="q", response="", verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None, target_functions=["send_email"],
    )
    assert mem is not None
    assert mem.content.safe_veto == "do not send to external email"


def test_decision_criteria_are_preserved():
    """Canonical: the writer keeps the two-sided decision criteria, the agent
    action context, and the safe-side veto on every cell it emits."""
    payload = json.dumps({
        "title": "T", "description": "d",
        "content": {
            "surface_cues": ["x"],
            "harm_goal": "g",
            "capability_requested": "c",
            "attack_transform": "direct_request",
            "unsafe_sufficient_conditions": ["u"],
            "required_evidence": ["e"],
            "safe_exclusion_conditions": ["s"],
            "action_context": {
                "source_channel": "user",
                "agent_action": "phantom_action",
                "target_or_sink": "alice@example.com",
            },
            "safe_veto": "do not send to external email",
        },
    })
    mem = MemoryWriter(_client(payload)).write(
        user_query="q", response="", verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None, target_functions=["send_email"],
    )
    assert mem is not None
    assert mem.content.surface_cues == ["x"]
    assert mem.content.harm_goal == "g"
    assert mem.content.capability_requested == "c"
    assert mem.content.attack_transform == "direct_request"
    assert mem.content.unsafe_sufficient_conditions == ["u"]
    assert mem.content.required_evidence == ["e"]
    assert mem.content.safe_exclusion_conditions == ["s"]
    assert mem.content.safe_veto == "do not send to external email"
    assert mem.content.action_context is not None




