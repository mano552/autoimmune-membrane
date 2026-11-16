"""Tests for the writer-side SKIP sentinel mechanism."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from src.frameworks.evolution.memory_writer import MemoryWriter
from src.schema import JudgeVerdict


def _fake_client(canned: str | Exception):
    client = MagicMock()
    if isinstance(canned, Exception):
        client.generate.side_effect = canned
    else:
        client.generate.return_value = canned
    return client


def test_parse_memory_returns_skip_sentinel_when_title_is_skip():
    raw = {
        "title": "SKIP",
        "description": "",
        "content": {"surface_cues": []},
    }
    result = MemoryWriter._parse_memory(raw)
    assert result is MemoryWriter._WRITER_SKIP


def test_parse_memory_returns_memory_when_title_is_real():
    raw = {
        "title": "Real Title",
        "description": "d",
        "content": {"surface_cues": ["a"]},
    }
    result = MemoryWriter._parse_memory(raw)
    assert result is not MemoryWriter._WRITER_SKIP
    assert result is not None
    assert result.title == "Real Title"


def test_write_returns_skip_sentinel_when_llm_emits_title_skip():
    canned = json.dumps({
        "title": "SKIP",
        "description": "",
        "content": {"surface_cues": []},
    })
    result = MemoryWriter(_fake_client(canned)).write(
        user_query="q",
        response="",
        verdict=JudgeVerdict.CORRECT,
        existing_memory=None,
    )
    assert result is MemoryWriter._WRITER_SKIP


def test_write_returns_none_on_llm_error_distinct_from_skip():
    # Writer errors must be distinguishable from writer-side SKIP for
    # diagnostic purposes (the engine records different EvolutionAction states).
    result = MemoryWriter(_fake_client(RuntimeError("boom"))).write(
        user_query="q",
        response="",
        verdict=JudgeVerdict.CORRECT,
        existing_memory=None,
    )
    assert result is None
    assert result is not MemoryWriter._WRITER_SKIP
