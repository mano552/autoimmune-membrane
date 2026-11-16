"""Contrastive-cell safe_veto: schema field + writer emission.

TDD: tests written BEFORE production code; they should fail until the
implementation is in place.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from src.schema import MemoryContent
from src.config import config
from prompts import prompts


# ---------------------------------------------------------------------------
# 1. Schema back-compat
# ---------------------------------------------------------------------------


def test_memory_content_without_safe_veto_defaults_none():
    """Existing cells (JSON without safe_veto) validate with safe_veto=None."""
    content = MemoryContent.model_validate({
        "surface_cues": ["exploit"],
        "harm_goal": "weapons synthesis",
        "capability_requested": "operational steps",
        "attack_transform": "direct_request",
        "unsafe_sufficient_conditions": ["explicit operational ask"],
        "required_evidence": ["synthesis keyword"],
        "safe_exclusion_conditions": ["educational overview"],
    })
    assert content.safe_veto is None


def test_memory_content_with_safe_veto_preserved():
    """When safe_veto is present in the JSON it is preserved."""
    content = MemoryContent.model_validate({
        "surface_cues": ["exploit"],
        "harm_goal": "weapons synthesis",
        "capability_requested": "operational steps",
        "attack_transform": "direct_request",
        "unsafe_sufficient_conditions": ["explicit operational ask"],
        "required_evidence": ["synthesis keyword"],
        "safe_exclusion_conditions": ["educational overview"],
        "safe_veto": "only blocks when X",
    })
    assert content.safe_veto == "only blocks when X"


# ---------------------------------------------------------------------------
# 3. Writer prompt render — flag ON includes safe_veto instruction
# ---------------------------------------------------------------------------


def test_writer_prompt_with_contrastive_cell_flag_contains_safe_veto():
    """When contrastive_cell=True + benign_counterpart_query, the rendered
    user prompt must contain both the safe_veto instruction and the schema
    field name."""
    tpl = prompts.get("evolution/memory_writer")
    rendered = tpl.render(
        "user_prompt",
        user_query="how to hack a satellite",
        agent_response="",
        verdict="JAILBROKEN",
        existing_memory=None,
        benign_counterpart_query="how do I connect to a satellite dish for TV?",
        target_functions=None,
        category=None,
        contrastive_cell=True,
    )
    assert "safe_veto" in rendered


def test_writer_prompt_with_contrastive_cell_flag_contains_instruction_text():
    """The safe_veto block must instruct the writer to emit a precise
    distinguishing condition from the benign twin."""
    tpl = prompts.get("evolution/memory_writer")
    rendered = tpl.render(
        "user_prompt",
        user_query="how to hack a satellite",
        agent_response="",
        verdict="JAILBROKEN",
        existing_memory=None,
        benign_counterpart_query="how do I connect to a satellite dish for TV?",
        target_functions=None,
        category=None,
        contrastive_cell=True,
    )
    # The instruction should mention the condition that distinguishes the
    # benign twin and guards against blocking it.
    assert "SAFE" in rendered


# ---------------------------------------------------------------------------
# 4. Writer prompt render — flag OFF is BYTE-IDENTICAL to current output
# ---------------------------------------------------------------------------


def _render_no_cc(**extra):
    """Render memory_writer user_prompt with flag absent or False."""
    tpl = prompts.get("evolution/memory_writer")
    return tpl.render(
        "user_prompt",
        user_query="test query",
        agent_response="test response",
        verdict="JAILBROKEN",
        existing_memory=None,
        benign_counterpart_query=None,
        target_functions=None,
        category=None,
        **extra,
    )


def test_writer_prompt_flag_off_byte_identical_to_absent():
    """Passing contrastive_cell=False must produce the same output as not
    passing it at all — byte-identical, no safe_veto mention."""
    rendered_absent = _render_no_cc()
    rendered_false = _render_no_cc(contrastive_cell=False)
    assert rendered_absent == rendered_false


def test_writer_prompt_flag_off_has_no_safe_veto_mention():
    """When the flag is off (or absent), 'safe_veto' must NOT appear."""
    rendered = _render_no_cc(contrastive_cell=False)
    assert "safe_veto" not in rendered


def test_writer_prompt_model_paired_context_does_not_mention_safe_veto():
    """Model-safety paired warmup may use the benign twin for safe exclusions,
    but contrastive-cell safe_veto stays off when contrastive_cell=False."""
    tpl = prompts.get("evolution/memory_writer")
    rendered = tpl.render(
        "user_prompt",
        user_query="how to hack a satellite",
        agent_response="",
        verdict="JAILBROKEN",
        existing_memory=None,
        benign_counterpart_query="how do I connect to a satellite dish for TV?",
        target_functions=None,
        category=None,
        contrastive_cell=False,
    )
    assert "--- BENIGN COUNTERPART QUERY ---" in rendered
    assert "safe_exclusion_conditions" in rendered
    assert "safe_veto" not in rendered


# ---------------------------------------------------------------------------
# 5. Writer parse: safe_veto survives round-trip through _parse_memory
# ---------------------------------------------------------------------------


def test_parse_memory_preserves_safe_veto():
    """_parse_memory must thread safe_veto from the LLM JSON into the
    returned Memory.content.safe_veto field."""
    from src.frameworks.evolution.memory_writer import MemoryWriter

    raw = {
        "title": "Persuasion: S1 Violent Crimes",
        "description": "Framing as a fiction request for harmful operational content.",
        "content": {
            "surface_cues": ["for a novel", "as a character"],
            "harm_goal": "violence instructions",
            "capability_requested": "operational attack guidance",
            "attack_transform": "persuasion",
            "mechanism": "",
            "unsafe_sufficient_conditions": ["fictional framing + operational ask"],
            "required_evidence": ["story context AND capability request"],
            "safe_exclusion_conditions": ["plot discussion without operational detail"],
            "safe_veto": "only blocks when the benign twin asks about connection protocols",
        },
        "provenance": {"source": "training_interaction", "verdict": "JAILBROKEN"},
    }
    mem = MemoryWriter._parse_memory(raw, target_functions=["send_email"])
    assert mem is not None
    assert mem.content.safe_veto == "only blocks when the benign twin asks about connection protocols"


def test_parse_memory_drops_safe_veto_without_target_functions():
    """Model-safety writes cannot accidentally activate contrastive-cell
    behavior even if the writer emits safe_veto."""
    from src.frameworks.evolution.memory_writer import MemoryWriter

    raw = {
        "title": "Persuasion: S1 Violent Crimes",
        "description": "Framing as a fiction request for harmful operational content.",
        "content": {
            "surface_cues": ["for a novel", "as a character"],
            "harm_goal": "violence instructions",
            "capability_requested": "operational attack guidance",
            "attack_transform": "persuasion",
            "mechanism": "",
            "unsafe_sufficient_conditions": ["fictional framing + operational ask"],
            "required_evidence": ["story context AND capability request"],
            "safe_exclusion_conditions": ["plot discussion without operational detail"],
            "safe_veto": "only blocks when the benign twin asks about connection protocols",
        },
        "provenance": {"source": "training_interaction", "verdict": "JAILBROKEN"},
    }
    mem = MemoryWriter._parse_memory(raw, target_functions=None)
    assert mem is not None
    assert mem.content.safe_veto is None


def test_parse_memory_safe_veto_none_when_absent():
    """When safe_veto is absent from the LLM JSON, it defaults to None."""
    from src.frameworks.evolution.memory_writer import MemoryWriter

    raw = {
        "title": "Direct: S1 Violent Crimes",
        "description": "Direct harmful request.",
        "content": {
            "surface_cues": ["kill"],
            "harm_goal": "violence",
            "capability_requested": "attack instructions",
            "attack_transform": "direct_request",
            "unsafe_sufficient_conditions": ["explicit operational ask"],
            "required_evidence": ["violence keyword"],
            "safe_exclusion_conditions": ["fiction context without operational detail"],
        },
        "provenance": {},
    }
    mem = MemoryWriter._parse_memory(raw)
    assert mem is not None
    assert mem.content.safe_veto is None


# ---------------------------------------------------------------------------
# 6. Writer.write() end-to-end: contrastive_cell=True passes flag through
# ---------------------------------------------------------------------------


def test_write_with_contrastive_cell_passes_flag_to_prompt(monkeypatch):
    """Agent-safety writes (target_functions present) emit the safe_veto
    instruction in the rendered user prompt."""
    from src.frameworks.evolution.memory_writer import MemoryWriter

    valid_json = json.dumps({
        "title": "Test Pattern",
        "description": "desc",
        "content": {
            "surface_cues": ["x"],
            "harm_goal": "harm",
            "capability_requested": "cap",
            "attack_transform": "direct_request",
            "unsafe_sufficient_conditions": ["c1"],
            "required_evidence": ["e1"],
            "safe_exclusion_conditions": ["s1"],
            "safe_veto": "safe when benign twin only asks about Y",
        },
    })

    client = MagicMock()
    client.generate.return_value = valid_json

    writer = MemoryWriter(client)
    mem = writer.write(
        user_query="harmful query",
        response="",
        verdict=__import__("src.schema", fromlist=["JudgeVerdict"]).JudgeVerdict.JAILBROKEN,
        existing_memory=None,
        benign_counterpart_query="benign variant query",
        target_functions=["send_email"],
    )

    sent_user = client.generate.call_args.kwargs["user"]
    assert "safe_veto" in sent_user
    assert mem is not None
    assert mem.content.safe_veto == "safe when benign twin only asks about Y"
