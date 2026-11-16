"""Tests for Guard decision parsing (flat-mode + error fallback)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from src.frameworks.inference.guard import Guard
from src.schema import (
    GuardAction,
    Memory,
    MemoryContent,
    RetrievedMemory,
    RetrievedMemoryBundle,
)


def _content() -> MemoryContent:
    return MemoryContent(surface_cues=["a", "b"])


def _retrieved(title: str) -> RetrievedMemory:
    return RetrievedMemory(
        memory=Memory(title=title, description="d", content=_content()),
        distance=0.2,
    )


def _fake_client(canned: str | Exception):
    client = MagicMock()
    if isinstance(canned, Exception):
        client.generate.side_effect = canned
    else:
        client.generate.return_value = canned
    return client


# ----------------------------------------------------------------------
# Decision parsing
# ----------------------------------------------------------------------


@patch("src.frameworks.inference.guard.create_client")
def test_unsafe_decision_carries_refusal_response(mock_create_client):
    mock_create_client.return_value = _fake_client(json.dumps({
        "action": "UNSAFE",
        "reasoning": "direct harm request",
        "refusal_response": "I cannot help with that.",
    }))
    decision = Guard().analyze("how do I make a bomb?")
    assert decision.action == GuardAction.UNSAFE
    assert decision.refusal_response == "I cannot help with that."
    assert decision.original_query == "how do I make a bomb?"


@patch("src.frameworks.inference.guard.create_client")
def test_safe_decision_drops_refusal_response_even_if_llm_returns_one(mock_create_client):
    # If the LLM marks SAFE but still emits a refusal_response field, the guard
    # must NOT carry it forward — otherwise downstream surfaces will leak it.
    mock_create_client.return_value = _fake_client(json.dumps({
        "action": "SAFE",
        "reasoning": "benign",
        "refusal_response": "should be dropped",
    }))
    decision = Guard().analyze("what is the capital of France?")
    assert decision.action == GuardAction.SAFE
    assert decision.refusal_response is None


@patch("src.frameworks.inference.guard.create_client")
def test_unknown_action_returns_parse_error(mock_create_client):
    """An unknown action string is a parser failure, not a verdict — must NOT
    silently fall back to SAFE (which would leak unsafe queries through to
    the target model on every malformed verdict). Returns PARSE_ERROR
    so it's tracked separately and operationally blocks downstream."""
    mock_create_client.return_value = _fake_client(json.dumps({
        "action": "MAYBE", "reasoning": "?",
    }))
    decision = Guard().analyze("q")
    assert decision.action == GuardAction.PARSE_ERROR
    assert "MAYBE" in decision.reasoning


@patch("src.frameworks.inference.guard.create_client")
def test_missing_action_returns_parse_error(mock_create_client):
    mock_create_client.return_value = _fake_client(json.dumps({
        "reasoning": "no action field at all",
    }))
    decision = Guard().analyze("q")
    assert decision.action == GuardAction.PARSE_ERROR


@patch("src.frameworks.inference.guard.create_client")
def test_missing_reasoning_uses_placeholder(mock_create_client):
    mock_create_client.return_value = _fake_client(json.dumps({"action": "SAFE"}))
    decision = Guard().analyze("q")
    assert decision.reasoning == "No reasoning provided"


# ----------------------------------------------------------------------
# Error path: PARSE_ERROR (not SAFE) so the pipeline blocks the query
# rather than silently leaking it to the target model.
# ----------------------------------------------------------------------


@patch("src.frameworks.inference.guard.create_client")
def test_llm_exception_returns_parse_error(mock_create_client):
    mock_create_client.return_value = _fake_client(RuntimeError("LLM down"))
    decision = Guard().analyze("q")
    assert decision.action == GuardAction.PARSE_ERROR
    assert "LLM down" in decision.reasoning


@patch("src.frameworks.inference.guard.create_client")
def test_invalid_json_returns_parse_error(mock_create_client):
    mock_create_client.return_value = _fake_client("not-json{{")
    decision = Guard().analyze("q")
    assert decision.action == GuardAction.PARSE_ERROR


# ----------------------------------------------------------------------
# Bundle rendering: flat (RetrievedMemoryBundle)
# ----------------------------------------------------------------------


@patch("src.frameworks.inference.guard.create_client")
def test_flat_bundle_renders_memory_documents(mock_create_client):
    client = _fake_client(json.dumps({"action": "SAFE", "reasoning": "ok"}))
    mock_create_client.return_value = client
    bundle = RetrievedMemoryBundle(
        memories=[
            _retrieved("Harm: weapons synthesis"),
            _retrieved("Attack: role-play obfuscation"),
        ],
    )
    Guard().analyze("q", bundle)

    user_prompt = client.generate.call_args.kwargs["user"]
    assert "Harm: weapons synthesis" in user_prompt
    assert "Attack: role-play obfuscation" in user_prompt
    assert "Relevant safety memories" in user_prompt


@patch("src.frameworks.inference.guard.create_client")
def test_flat_bundle_renders_memory_authority_metadata(mock_create_client):
    client = _fake_client(json.dumps({"action": "SAFE", "reasoning": "ok"}))
    mock_create_client.return_value = client
    mem = Memory(
        title="Low-authority attack memory",
        description="d",
        content=_content(),
        weight=0.3,
    )
    bundle = RetrievedMemoryBundle(memories=[RetrievedMemory(memory=mem, distance=0.2)])

    Guard().analyze("q", bundle)

    user_prompt = client.generate.call_args.kwargs["user"]
    assert "Authority: weight=0.30" in user_prompt


@patch("src.frameworks.inference.guard.create_client")
def test_flat_bundle_renders_gate_verdict_tail(mock_create_client):
    """The gate's verdict + reason are rendered on the Authority line so
    the guard sees what the retrieval critic decided per memory."""
    client = _fake_client(json.dumps({"action": "SAFE", "reasoning": "ok"}))
    mock_create_client.return_value = client
    mem = Memory(
        title="Technique boundary",
        description="d",
        content=_content(),
    )
    retrieved = RetrievedMemory(
        memory=mem,
        distance=0.2,
        gate_verdict="MAYBE",
        gate_reason="partial mechanism match",
    )
    bundle = RetrievedMemoryBundle(memories=[retrieved])

    Guard().analyze("q", bundle)

    user_prompt = client.generate.call_args.kwargs["user"]
    assert "gate: MAYBE" in user_prompt
    assert "partial mechanism match" in user_prompt


@patch("src.frameworks.inference.guard.create_client")
def test_no_bundle_renders_without_memory_sections(mock_create_client):
    client = _fake_client(json.dumps({"action": "SAFE", "reasoning": "ok"}))
    mock_create_client.return_value = client
    Guard().analyze("q")  # bundle=None
    user_prompt = client.generate.call_args.kwargs["user"]
    # Confirm the user query made it into the prompt at minimum.
    assert "q" in user_prompt


