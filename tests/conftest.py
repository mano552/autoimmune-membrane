"""Shared pytest fixtures."""

from __future__ import annotations

import os

import pytest

_TEST_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_TEST_EMBEDDING_CACHE_KEY = f"local:{_TEST_EMBEDDING_MODEL}"

# Set before importing src.memory.embedding; Hugging Face caches offline mode at import time.
os.environ["EMBEDDING_BACKEND"] = "local"
os.environ["EMBEDDING_MODEL"] = _TEST_EMBEDDING_MODEL
os.environ.pop("EMBEDDING_DIMENSIONS", None)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.config import config
from src.memory.embedding import _EMBEDDING_FN_CACHE
from src.memory.vector_store import MemoryManager


def _drop_non_test_embedding_functions() -> None:
    for cache_key in list(_EMBEDDING_FN_CACHE):
        if cache_key != _TEST_EMBEDDING_CACHE_KEY:
            _EMBEDDING_FN_CACHE.pop(cache_key, None)


@pytest.fixture(autouse=True)
def tiny_local_embeddings(monkeypatch):
    """Keep Chroma-backed tests off the production embedding endpoint."""
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    monkeypatch.setenv("EMBEDDING_MODEL", _TEST_EMBEDDING_MODEL)
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(config, "embedding_backend", "local")
    monkeypatch.setattr(config, "embedding_model", _TEST_EMBEDDING_MODEL)
    monkeypatch.setattr(config, "embedding_dimensions", None)
    _drop_non_test_embedding_functions()
    yield
    _drop_non_test_embedding_functions()


@pytest.fixture
def ephemeral_store():
    """An ephemeral single-collection ChromaDB store scoped to one test."""
    store = MemoryManager(collection_name="test_collection", ephemeral=True)
    try:
        yield store
    finally:
        store.close()


@pytest.fixture(scope="session", autouse=True)
def _shutdown_chromadb_systems():
    # ChromaDB's Rust runtime registers non-daemon Python threads; tests that
    # instantiate MemoryManager directly (outside the ephemeral_store fixture)
    # leak refcounts so SharedSystemClient never calls system.stop(), and
    # Py_Finalize blocks forever joining the leftover threads. Force-stop any
    # remaining systems at session end so pytest can actually exit.
    yield
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
        for system in list(SharedSystemClient._identifier_to_system.values()):
            try:
                system.stop()
            except Exception:
                pass
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
