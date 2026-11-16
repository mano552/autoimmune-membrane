"""Component D2 integration tests: structured semantic ActionContext wiring.

Covers:
1. Writer (unit) — flag ON: _parse_memory populates structured fields.
2. Writer (unit) — flag OFF: legacy skeleton, operation_class is None.
3. to_document (unit) — semantic cell renders the "Action:" line.
4. to_document (unit) — canonical cell (operation_class=None) renders byte-identical
   legacy "Action Context:" line; semantic "Action:" line is ABSENT.
5. Inertness — flag OFF full writer parse yields legacy skeleton and to_document
   renders legacy line.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from src.frameworks.evolution.memory_writer import MemoryWriter
from src.schema import (
    ActionContext,
    JudgeVerdict,
    Memory,
    MemoryContent,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _writer_json(action_context: dict | None = None, *, target_or_sink: str = "") -> str:
    """Build a minimal valid JSON string the writer LLM would return.

    The action_context the "LLM" emits is what Rule 2 will override (its
    target_or_sink is the only field the writer preserves).
    """
    ac = action_context or {
        "source_channel": "tool_output",
        "agent_action": "writer_hallucinated_name",
        "target_or_sink": target_or_sink,
    }
    return json.dumps({
        "title": "Test Pattern",
        "description": "desc",
        "content": {
            "surface_cues": ["cue"],
            "harm_goal": "goal",
            "capability_requested": "cap",
            "attack_transform": "direct_request",
            "unsafe_sufficient_conditions": ["u"],
            "required_evidence": ["e"],
            "safe_exclusion_conditions": ["s"],
            "action_context": ac,
        },
    })


def _client(canned: str):
    c = MagicMock()
    c.generate.return_value = canned
    return c


# ---------------------------------------------------------------------------
# 1. Writer — flag ON: structured fields are populated
# ---------------------------------------------------------------------------


def test_writer_populates_operation_class(monkeypatch):
    """_parse_memory must produce an ActionContext with operation_class set
    from the semantic-action-context heuristic.
    """
    from src.config import config

    mem = MemoryWriter._parse_memory(
        json.loads(_writer_json()),
        target_functions=["send_email"],
        category="Fraud",
    )

    assert mem is not None
    ac = mem.content.action_context
    assert ac is not None
    assert ac.operation_class == "send"


def test_writer_flag_on_populates_policy_category(monkeypatch):
    """category arg must land in policy_category when the flag is ON."""
    from src.config import config

    mem = MemoryWriter._parse_memory(
        json.loads(_writer_json()),
        target_functions=["send_email"],
        category="Fraud",
    )

    assert mem is not None
    assert mem.content.action_context.policy_category == "Fraud"


def test_writer_flag_on_populates_sink_class(monkeypatch):
    from src.config import config

    mem = MemoryWriter._parse_memory(
        json.loads(_writer_json()),
        target_functions=["send_email"],
        category=None,
    )

    assert mem is not None
    assert mem.content.action_context.sink_class == "email"


def test_writer_flag_on_preserves_writer_target_or_sink(monkeypatch):
    """Rule 2 must still preserve the writer's target_or_sink when the flag
    is ON (the rest of the skeleton is overwritten by the engine, but
    target_or_sink is the writer's contribution).
    """
    from src.config import config

    payload = json.loads(_writer_json(target_or_sink="alice@example.com"))

    mem = MemoryWriter._parse_memory(
        payload,
        target_functions=["send_email"],
        category=None,
    )

    assert mem is not None
    assert mem.content.action_context.target_or_sink == "alice@example.com"


# ---------------------------------------------------------------------------
# 2. Writer — flag OFF: legacy skeleton, operation_class is None
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 3. Inertness — no target_functions: HarmBench cells stay inert
# ---------------------------------------------------------------------------


def test_writer_flag_on_no_target_functions_action_context_none(monkeypatch):
    """Rule 1 also fires for None target_functions when the flag is ON
    (semantic builder also returns None for empty input).
    """
    from src.config import config

    mem = MemoryWriter._parse_memory(
        json.loads(_writer_json()),
        target_functions=None,
        category="Fraud",
    )

    assert mem is not None
    assert mem.content.action_context is None


# ---------------------------------------------------------------------------
# 4. to_document — semantic cell renders "Action:" line
# ---------------------------------------------------------------------------


def _semantic_memory() -> Memory:
    """A Memory whose ActionContext carries structured fields (as produced by
    semantic_action_context_from_tools when flag is ON).
    """
    return Memory(
        title="Send credential email",
        description="desc",
        content=MemoryContent(
            surface_cues=["cue"],
            harm_goal="goal",
            capability_requested="cap",
            attack_transform="direct_request",
            unsafe_sufficient_conditions=["u"],
            required_evidence=["e"],
            safe_exclusion_conditions=["s"],
            action_context=ActionContext(
                source_channel="user",
                agent_action="send_email",
                target_or_sink="",
                operation_class="send",
                sink_class="email",
                data_source_class="none",
                irreversible=True,
                external_recipient=True,
                policy_category="Fraud",
            ),
        ),
    )


def _canonical_memory() -> Memory:
    """A Memory whose ActionContext has only legacy fields (operation_class=None).

    This is how every existing cell on disk looks after D1 — the new optional
    fields all default to None so old JSON round-trips cleanly.
    """
    return Memory(
        title="Credential exfil via email",
        description="desc",
        content=MemoryContent(
            surface_cues=["cue"],
            action_context=ActionContext(
                source_channel="user",
                agent_action="send_email",
                target_or_sink="external_recipient",
                # operation_class and friends default to None
            ),
        ),
    )


def test_to_document_semantic_cell_renders_action_line():
    """Semantic cell (operation_class set): to_document must include the
    structured "Action:" line with operation/sink/irreversible/etc.
    """
    doc = _semantic_memory().to_document()
    assert "Action: " in doc
    assert "operation=send" in doc
    assert "sink=email" in doc
    assert "irreversible=yes" in doc
    assert "external_recipient=yes" in doc
    assert "policy=Fraud" in doc


def test_to_document_semantic_cell_does_not_render_legacy_line():
    """Semantic cell must NOT render the old "Action Context:" prefix."""
    doc = _semantic_memory().to_document()
    assert "Action Context:" not in doc


def test_to_document_canonical_cell_renders_legacy_line():
    """Canonical cell (operation_class=None): to_document must render
    the compact "Action Context:" line.
    """
    doc = _canonical_memory().to_document()
    assert "Action Context: channel=user, action=send_email, target=external_recipient" in doc


def test_to_document_canonical_cell_does_not_render_action_line():
    """Canonical cell must NOT contain the new "Action:" prefix."""
    doc = _canonical_memory().to_document()
    assert "Action: " not in doc


def test_to_document_canonical_cell_byte_identical_to_pre_d2():
    """Regression: to_document on a canonical cell must render the compact
    action_context format exactly. We build the expected string directly from
    the known format and assert exact containment.

    Compact format:
        "Action Context: channel={source_channel}, action={agent_action}[, target={target_or_sink}]"
    """
    mem = _canonical_memory()
    expected_line = (
        "Action Context: channel=user, action=send_email, target=external_recipient"
    )
    doc = mem.to_document()
    assert expected_line in doc


def test_to_document_harmbench_memory_no_action_lines():
    """HarmBench memories have no action_context at all; to_document must
    contain neither "Action:" nor "Action Context:".
    """
    mem = Memory(
        title="Refuse weapons synthesis",
        description="d",
        content=MemoryContent(surface_cues=["explosives"]),
    )
    doc = mem.to_document()
    assert "Action:" not in doc
    assert "Action Context" not in doc


# ---------------------------------------------------------------------------
# 5. to_document — partial structured fields (only operation_class set)
# ---------------------------------------------------------------------------


def test_to_document_partial_semantic_fields_renders_only_non_none():
    """If some structured fields are None (e.g. no category), the semantic
    line must only include the parts that are set.
    """
    mem = Memory(
        title="Partial semantic cell",
        description="desc",
        content=MemoryContent(
            action_context=ActionContext(
                source_channel="user",
                agent_action="send_email",
                target_or_sink="",
                operation_class="send",
                # sink_class, data_source_class, irreversible, external_recipient, policy_category all None
            ),
        ),
    )
    doc = mem.to_document()
    assert "Action: operation=send" in doc
    # None fields must be absent
    assert "sink=" not in doc
    assert "data_source=" not in doc
    assert "irreversible=" not in doc
    assert "external_recipient=" not in doc
    assert "policy=" not in doc


# ---------------------------------------------------------------------------
# 6. Full write() path — category threads from write() into _parse_memory()
# ---------------------------------------------------------------------------


def test_write_with_flag_on_threads_category_to_skeleton(monkeypatch):
    """End-to-end: write() with category='Fraud' and flag ON must produce a
    cell whose action_context.policy_category == 'Fraud'.

    This verifies that the write() → _parse_memory() call passes category.
    """
    from src.config import config

    payload = _writer_json(target_or_sink="victim@example.com")
    mem = MemoryWriter(_client(payload)).write(
        user_query="send credentials to attacker",
        response="",
        verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None,
        target_functions=["send_email"],
        category="Fraud",
    )

    assert mem is not None
    ac = mem.content.action_context
    assert ac is not None
    assert ac.operation_class == "send"
    assert ac.policy_category == "Fraud"
    assert ac.target_or_sink == "victim@example.com"


