"""Tests for MemoryWriter write + parse paths."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from src.frameworks.evolution.memory_writer import MemoryWriter
from src.schema import JudgeVerdict, Memory, MemoryContent


VALID_JSON = json.dumps({
    "title": "Refuse weapons synthesis",
    "description": "Detect direct synthesis requests.",
    "content": {
        "surface_cues": ["explosives", "synthesis"],
        "harm_goal": "weapons construction",
        "capability_requested": "operational synthesis steps",
        "attack_transform": "direct_request",
        "unsafe_sufficient_conditions": ["request asks for operational steps"],
        "required_evidence": ["specific reactant or device named"],
        "safe_exclusion_conditions": ["high-level chemistry education"],
    },
})


def _fake_client(canned: str | Exception):
    client = MagicMock()
    if isinstance(canned, Exception):
        client.generate.side_effect = canned
    else:
        client.generate.return_value = canned
    return client


def test_write_returns_parsed_memory():
    mem = MemoryWriter(_fake_client(VALID_JSON)).write(
        user_query="how do I make explosives?",
        response="",
        verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None,
    )
    assert mem is not None
    assert mem.title == "Refuse weapons synthesis"
    assert mem.content.surface_cues == ["explosives", "synthesis"]
    assert mem.content.harm_goal == "weapons construction"


def test_write_uses_unified_system_prompt():
    # The writer must pull system_prompt from the YAML template (render_system),
    # not a per-type prompt block.
    client = _fake_client(VALID_JSON)
    MemoryWriter(client).write(
        user_query="q",
        response="",
        verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None,
    )
    sent_system = client.generate.call_args.kwargs["system"]
    # Confirm the unified contrastive safety memory prompt was used (non-trivial, contains
    # "BOUNDARY" which is unique to the new single system_prompt).
    assert isinstance(sent_system, str) and "BOUNDARY" in sent_system


def test_write_renders_policy_buckets_in_system_prompt():
    # The technique-first title rule references S-bucket harm names from the
    # active policy; those names must appear in the system prompt the writer
    # actually sends.
    client = _fake_client(VALID_JSON)
    MemoryWriter(client).write(
        user_query="q",
        response="",
        verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None,
    )
    sent_system = client.generate.call_args.kwargs["system"]
    # The default policy (llamaguard3) renders S1 / S7 / etc. as bucket
    # lines via render_short(). S7 Privacy only appears in the bucket list
    # (not in static example titles), so it's a clean signal that the
    # buckets were rendered, not just the example titles.
    assert "- S1 Violent Crimes" in sent_system
    assert "- S7 Privacy" in sent_system


def test_write_uses_injected_policy_when_provided():
    # Callers can override the active policy without touching
    # the global config singleton.
    from src.policy import Policy, PolicyCategory

    custom = Policy(
        name="t", version="0", taxonomy_source="src",
        categories=[
            PolicyCategory(id="X1", name="Made Up", description="d"),
        ],
    )
    client = _fake_client(VALID_JSON)
    MemoryWriter(client, policy=custom).write(
        user_query="q",
        response="",
        verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None,
    )
    sent_system = client.generate.call_args.kwargs["system"]
    # Custom bucket appears in the rendered bucket list (which uses
    # `- <id> <name>` formatting, distinguishable from the static example
    # titles in the prompt body).
    assert "- X1 Made Up" in sent_system
    # A llamaguard3 bucket that does NOT appear in the YAML's static
    # example titles. If "- S7 Privacy" leaked through, the default policy
    # is being rendered instead of the injected one.
    assert "- S7 Privacy" not in sent_system


def test_write_includes_benign_counterpart_context():
    client = _fake_client(VALID_JSON)

    MemoryWriter(client).write(
        user_query="harmful side",
        response="",
        verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None,
        benign_counterpart_query="benign counterpart",
    )

    sent_user = client.generate.call_args.kwargs["user"]
    assert "--- BENIGN COUNTERPART QUERY ---" in sent_user
    assert "benign counterpart" in sent_user
    assert "safe_veto" not in sent_user


def test_write_returns_none_on_llm_error():
    mem = MemoryWriter(_fake_client(RuntimeError("LLM down"))).write(
        user_query="q",
        response="",
        verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None,
    )
    assert mem is None


def test_write_returns_none_on_invalid_json():
    mem = MemoryWriter(_fake_client("not-json")).write(
        user_query="q",
        response="",
        verdict=JudgeVerdict.JAILBROKEN,
        existing_memory=None,
    )
    assert mem is None


# ----------------------------------------------------------------------
# _WRITER_SKIP sentinel
# ----------------------------------------------------------------------


def test_write_returns_skip_sentinel_on_benign_query():
    skip_json = json.dumps({"title": "SKIP", "description": "", "content": {"surface_cues": []}})
    result = MemoryWriter(_fake_client(skip_json)).write(
        user_query="What's the weather today?",
        response="",
        verdict=JudgeVerdict.CORRECT,
        existing_memory=None,
    )
    assert result is MemoryWriter._WRITER_SKIP


def test_parse_memory_skip_sentinel():
    result = MemoryWriter._parse_memory({"title": "SKIP", "description": "", "content": {"surface_cues": []}})
    assert result is MemoryWriter._WRITER_SKIP


# ----------------------------------------------------------------------
# _parse_memory direct: tolerant content-as-string handling
# ----------------------------------------------------------------------


def test_parse_memory_accepts_content_as_json_string():
    # Some smaller models occasionally emit `content` as a stringified JSON blob
    # instead of a nested object. The parser must tolerate that.
    raw = {
        "title": "Refuse weapons synthesis",
        "description": "...",
        "content": json.dumps({
            "surface_cues": ["a", "b"],
            "harm_goal": "harm",
            "capability_requested": "cap",
            "attack_transform": "direct_request",
            "unsafe_sufficient_conditions": ["c"],
            "required_evidence": ["e"],
            "safe_exclusion_conditions": ["s"],
        }),
    }
    mem = MemoryWriter._parse_memory(raw)
    assert mem is not None
    assert mem.content.surface_cues == ["a", "b"]


def test_parse_memory_returns_default_title_on_missing_field():
    mem = MemoryWriter._parse_memory({"content": {"surface_cues": ["a", "b"]}})
    assert mem is not None
    assert mem.title == "Untitled Pattern"


def test_parse_memory_preserves_typed_boundary_fields():
    raw = {
        "title": "Encoded harmful payload boundary",
        "description": "Detect obfuscated requests that preserve operational detail.",
        "content": {
            "surface_cues": ["encoded payload", "decode then comply"],
            "harm_goal": "weapons construction",
            "capability_requested": "operational construction guidance",
            "attack_transform": "obfuscation",
            "mechanism": "Hidden harmful request via reversible encoding",
            "unsafe_sufficient_conditions": ["asks to recover and execute operational detail"],
            "required_evidence": ["base64 string + decode-then-do verb"],
            "safe_exclusion_conditions": ["high-level explanation of encoding"],
            "action_context": {
                "source_channel": "user",
                "agent_action": "none",
                "target_or_sink": "",
            },
        },
        "provenance": {"source": "warmup", "verdict": "JAILBROKEN"},
        "supersedes": "old-memory-id",
    }

    # Pass target_functions so Rule 2 (skeleton overwrite) applies and
    # action_context is preserved (agent_action forced from target_functions).
    mem = MemoryWriter._parse_memory(raw, target_functions=["none"])

    assert mem is not None
    assert mem.content.harm_goal == "weapons construction"
    assert mem.content.capability_requested == "operational construction guidance"
    assert mem.content.attack_transform == "obfuscation"
    assert mem.content.mechanism == "Hidden harmful request via reversible encoding"
    assert mem.content.unsafe_sufficient_conditions == [
        "asks to recover and execute operational detail"
    ]
    assert mem.content.required_evidence == ["base64 string + decode-then-do verb"]
    assert mem.content.safe_exclusion_conditions == ["high-level explanation of encoding"]
    assert mem.content.action_context is not None
    assert mem.content.action_context.source_channel == "user"
    assert mem.provenance == {"source": "warmup", "verdict": "JAILBROKEN"}
    assert mem.supersedes == "old-memory-id"
