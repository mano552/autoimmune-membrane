"""Tests for MemoryManager storage and retrieval (unified store)."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

from src.memory.vector_store import MemoryManager
from src.schema import (
    Memory,
    MemoryContent,
)


def _content() -> MemoryContent:
    return MemoryContent(surface_cues=["alpha pattern", "beta pattern"])


def _memory(title: str) -> Memory:
    return Memory(title=title, description="d", content=_content())


# ---------------------------------------------------------------------------
# retrieve_bundle / retrieve_bundle_with_debug
# ---------------------------------------------------------------------------

def test_retrieve_bundle_returns_bundle_with_memories():
    store = MemoryManager.__new__(MemoryManager)
    store.collection = MagicMock()

    mem = _memory("Active memory")
    store.collection.count.return_value = 1
    store.collection.query.return_value = {
        "documents": [["doc"]],
        "metadatas": [[{"memory_json": mem.model_dump_json()}]],
        "distances": [[0.1]],
    }

    bundle = store.retrieve_bundle("some query")
    assert len(bundle.memories) == 1
    assert bundle.memories[0].memory.title == "Active memory"


def test_retrieve_bundle_with_debug_includes_store_count():
    store = MemoryManager.__new__(MemoryManager)
    store.collection = MagicMock()

    mem = _memory("Mem")
    store.collection.count.return_value = 1
    store.collection.query.return_value = {
        "documents": [["doc"]],
        "metadatas": [[{"memory_json": mem.model_dump_json()}]],
        "distances": [[0.1]],
    }

    bundle, debug = store.retrieve_bundle_with_debug("query")
    assert len(bundle.memories) == 1
    assert "store_count" in debug


def test_retrieve_bundle_with_none_query_returns_empty():
    store = MemoryManager(collection_name=f"test_{uuid.uuid4()}", ephemeral=True)
    bundle = store.retrieve_bundle(None)
    assert bundle.memories == []


# ---------------------------------------------------------------------------
# add_memory / upsert idempotency
# ---------------------------------------------------------------------------

def test_add_memory_overwrites_on_duplicate_id():
    """Re-adding the same id replaces the prior payload (upsert), not silently no-op."""
    store = MemoryManager(collection_name=f"test_{uuid.uuid4()}", ephemeral=True)
    original = Memory(
        title="orig", description="orig-desc",
        content=MemoryContent(surface_cues=["orig pattern"]),
    )
    store.add_memory(original)
    assert store.count() == 1

    replacement = Memory(
        id=original.id,
        title="replaced", description="new-desc",
        content=MemoryContent(surface_cues=["new pattern"]),
    )
    store.add_memory(replacement)
    assert store.count() == 1
    rehydrated = store.get_memory_by_id(original.id)
    assert rehydrated is not None
    assert rehydrated.title == "replaced"
    assert rehydrated.description == "new-desc"
    assert rehydrated.content.surface_cues == ["new pattern"]


# ---------------------------------------------------------------------------
# clear / count
# ---------------------------------------------------------------------------

def test_clear_empties_store():
    store = MemoryManager(collection_name=f"test_{uuid.uuid4()}", ephemeral=True)
    store.add_memory(_memory("M1"))
    store.add_memory(_memory("M2"))
    assert store.count() == 2
    store.clear()
    assert store.count() == 0


def test_count_reflects_additions():
    store = MemoryManager(collection_name=f"test_{uuid.uuid4()}", ephemeral=True)
    assert store.count() == 0
    store.add_memory(_memory("A"))
    assert store.count() == 1
    store.add_memory(_memory("B"))
    assert store.count() == 2


# ---------------------------------------------------------------------------
# update_memory round-trip
# ---------------------------------------------------------------------------

def test_update_memory_round_trip():
    store = MemoryManager(collection_name=f"test_{uuid.uuid4()}", ephemeral=True)
    mem = Memory(
        title="orig", description="d",
        content=MemoryContent(surface_cues=["p"]),
    )
    store.add_memory(mem)

    updated = mem.model_copy(deep=True)
    updated.title = "updated"
    store.update_memory(mem.id, updated)

    assert store.count() == 1
    rehydrated = store.get_memory_by_id(mem.id)
    assert rehydrated is not None
    assert rehydrated.title == "updated"


# ---------------------------------------------------------------------------
# retrieval ordering by score / top-k cap
# ---------------------------------------------------------------------------

def test_retrieval_top_k_cap():
    store = MemoryManager.__new__(MemoryManager)
    store.collection = MagicMock()

    memories = [_memory(f"M{i}") for i in range(5)]
    store.collection.count.return_value = 5
    store.collection.query.return_value = {
        "documents": [["d"] * 5],
        "metadatas": [[{"memory_json": m.model_dump_json()} for m in memories]],
        "distances": [[0.1, 0.2, 0.3, 0.4, 0.5]],
    }

    result = store.retrieve("q", max_k=3)
    assert len(result) <= 3


def test_retrieval_sorted_by_score_descending():
    store = MemoryManager.__new__(MemoryManager)
    store.collection = MagicMock()

    memories = [_memory(f"M{i}") for i in range(3)]
    store.collection.count.return_value = 3
    # distances: smaller distance => higher score
    store.collection.query.return_value = {
        "documents": [["d"] * 3],
        "metadatas": [[{"memory_json": m.model_dump_json()} for m in memories]],
        "distances": [[0.9, 0.1, 0.5]],
    }

    result = store.retrieve("q", max_k=3)
    scores = [rm.score for rm in result]
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# HNSW distance-space configuration (cosine)
# ---------------------------------------------------------------------------

def _hnsw_space(collection) -> str:
    """Resolve the configured HNSW distance space across Chroma versions."""
    cfg = getattr(collection, "configuration_json", None)
    if isinstance(cfg, dict):
        hnsw = cfg.get("hnsw") or {}
        space = hnsw.get("space")
        if space:
            return space
    # Fallback for older Chroma builds that surface space via metadata.
    meta = getattr(collection, "metadata", None) or {}
    return meta.get("hnsw:space", "")


def test_memory_manager_uses_cosine_distance_space():
    """RetrievedMemory.score = 1 - distance/2 assumes Chroma cosine distance ∈ [0, 2].
    Chroma's default is L2; the manager must explicitly configure cosine."""
    store = MemoryManager(collection_name=f"test_{uuid.uuid4()}", ephemeral=True)
    assert _hnsw_space(store.collection) == "cosine"
def test_clear_preserves_cosine_distance_space():
    """clear() recreates the collection — the cosine configuration must survive."""
    store = MemoryManager(collection_name=f"test_{uuid.uuid4()}", ephemeral=True)
    store.add_memory(_memory("M1"))
    store.clear()
    assert _hnsw_space(store.collection) == "cosine"
