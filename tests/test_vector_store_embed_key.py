"""embed_key parameter on add_memory / update_memory / retrieve."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from src.memory.vector_store import MemoryManager
from src.schema import Memory, MemoryContent


def _make_mem(title: str = "T") -> Memory:
    return Memory(
        title=title,
        description="d",
        content=MemoryContent(
            surface_cues=["c"],
            harm_goal="g",
            capability_requested="cap",
            attack_transform="direct_request",
            unsafe_sufficient_conditions=["u"],
            required_evidence=["e"],
            safe_exclusion_conditions=["s"],
        ),
        weight=1.0,
    )


@pytest.fixture
def mm():
    m = MemoryManager(persist_directory=None, ephemeral=True)
    try:
        yield m
    finally:
        m.close()


def test_add_memory_default_uses_to_document(mm):
    mem = _make_mem()
    expected_doc = mem.to_document()
    with patch.object(mm.collection, "upsert", wraps=mm.collection.upsert) as spy:
        mm.add_memory(mem)
        kwargs = spy.call_args.kwargs
        assert kwargs["documents"] == [expected_doc]


def test_add_memory_embed_key_overrides_document(mm):
    mem = _make_mem()
    with patch.object(mm.collection, "upsert", wraps=mm.collection.upsert) as spy:
        mm.add_memory(mem, embed_key="custom-key | query")
        kwargs = spy.call_args.kwargs
        assert kwargs["documents"] == ["custom-key | query"]


def test_retrieve_default_query_text(mm):
    mm.add_memory(_make_mem())
    with patch.object(mm.collection, "query", wraps=mm.collection.query) as spy:
        mm.retrieve_bundle_with_debug("hello world")
        kwargs = spy.call_args.kwargs
        assert kwargs["query_texts"] == ["hello world"]


def test_retrieve_embed_key_overrides_query_text(mm):
    mm.add_memory(_make_mem())
    with patch.object(mm.collection, "query", wraps=mm.collection.query) as spy:
        mm.retrieve_bundle_with_debug("hello world", embed_key="plan_sig | hello world")
        kwargs = spy.call_args.kwargs
        assert kwargs["query_texts"] == ["plan_sig | hello world"]


def test_retrieve_embed_key_none_falls_back(mm):
    """embed_key=None must behave exactly like the pre-change path (HarmBench)."""
    mm.add_memory(_make_mem())
    with patch.object(mm.collection, "query", wraps=mm.collection.query) as spy:
        mm.retrieve_bundle_with_debug("hello world", embed_key=None)
        kwargs = spy.call_args.kwargs
        assert kwargs["query_texts"] == ["hello world"]


def test_update_memory_preserves_embed_key(mm):
    mem = _make_mem()
    mm.add_memory(mem, embed_key="orig-key")
    updated = mem.model_copy(deep=True)
    updated.title = "T2"
    with patch.object(mm.collection, "upsert", wraps=mm.collection.upsert) as spy:
        mm.update_memory(mem.id, updated, embed_key="updated-key")
        kwargs = spy.call_args.kwargs
        assert kwargs["documents"] == ["updated-key"]
