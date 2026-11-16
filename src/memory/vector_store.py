"""ChromaDB wrapper for safety memory storage and retrieval."""

from __future__ import annotations

import json
import threading
from typing import Dict, List, Optional

# tqdm constructs a multiprocessing.RLock the first time it is used. On
# Python 3.13 + macOS, when sentence_transformers' encode() triggers this
# under an active asyncio / inspect_ai event loop, fork_exec for the
# resource_tracker fails with "bad value(s) in fds_to_keep" — which
# bubbles up as the chromadb collection.add() throwing and silently
# losing the write. Pre-seeding tqdm's lock with a plain threading.RLock
# avoids the fork entirely.
import tqdm  # noqa: E402
tqdm.tqdm.set_lock(threading.RLock())

import chromadb  # noqa: E402
from chromadb.api.types import Documents, EmbeddingFunction  # noqa: E402
from chromadb.config import Settings  # noqa: E402

from src.config import config
from src.memory.embedding import get_embedding_function
from src.schema import Memory, RetrievedMemory, RetrievedMemoryBundle


# Chroma HNSW collection configuration. The default `space` is L2 — the
# RetrievedMemory.score formula `1 - distance/2` assumes Chroma cosine
# distance ∈ [0, 2], so we must set this explicitly. Existing persisted
# stores under outputs/.chroma_db were built with the default L2; the
# collection metric is sticky, so they need to be cleared and rebuilt
# (rm -rf outputs/.chroma_db) before the score formula is meaningful.
_HNSW_COSINE = {"hnsw": {"space": "cosine"}}


def _embedding_function() -> EmbeddingFunction[Documents]:
    """Return a cached embedding function for the configured model.

    Documents go through ``__call__`` (with the model's document prompt);
    queries go through ``embed_query`` (query prompt). The concrete class
    depends on ``config.embedding_backend`` — ``local`` returns a
    ``PrefixAwareEmbeddingFunction`` (in-process SentenceTransformer);
    ``vllm`` returns a ``RemoteEmbeddingFunction`` that hits an OpenAI-
    compatible /v1/embeddings endpoint. Models without configured prompts
    degrade to plain encoding.
    """
    return get_embedding_function(config.embedding_model)


class MemoryManager:
    """Manages persistent storage and retrieval of safety memories using ChromaDB."""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        ephemeral: bool = False,
    ):
        self.collection_name = collection_name or config.chroma_collection_name

        if ephemeral:
            self.client = chromadb.EphemeralClient(
                settings=Settings(anonymized_telemetry=False, allow_reset=True)
            )
        else:
            persist_dir = persist_directory or config.chroma_persist_dir
            self.client = chromadb.PersistentClient(
                path=persist_dir,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                )
            )

        self.collection = self._open_collection()

    def _open_collection(self):
        """Get-or-create the backing Chroma collection with the cosine metric."""
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Safety memories for self-evolving agent"},
            configuration=_HNSW_COSINE,
            embedding_function=_embedding_function(),
        )

    def close(self) -> None:
        # ChromaDB's Rust runtime spawns non-daemon threads; without an
        # explicit client.close() they keep the process alive at Py_Finalize.
        client = getattr(self, "client", None)
        if client is None:
            return
        self.client = None
        try:
            client.close()
        except Exception:
            pass

    def __enter__(self) -> "MemoryManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def add_memory(
        self,
        memory: Memory,
        embed_key: Optional[str] = None,
    ) -> str:
        """Upsert a memory.

        ``embed_key`` overrides the embedded document text. When None (the
        HarmBench path and any pre-change caller), embeds ``memory.to_document()``.
        The full Memory still round-trips via ``memory_json`` in metadata, so
        ``embed_key`` affects only the vector representation, not the rendered
        guard prompt.
        """
        document = embed_key if embed_key is not None else memory.to_document()
        metadata = memory.to_metadata()
        metadata["memory_json"] = memory.model_dump_json()

        # upsert (not add): chromadb's add() silently no-ops on duplicate ids
        # (just logs a warning). update_memory does delete-then-add and is
        # racy; upsert makes both paths idempotent and safe under concurrent
        # writers.
        self.collection.upsert(
            documents=[document],
            metadatas=[metadata],
            ids=[memory.id],
        )

        return memory.id

    def retrieve(
        self,
        query: str,
        max_k: Optional[int] = None,
        embed_key: Optional[str] = None,
    ) -> List[RetrievedMemory]:
        """Top-K retrieval, sorted by similarity score descending.

        ``max_k`` defaults to ``config.retrieval_max_k``.
        """
        kept, _ = self._retrieve_internal(query, max_k=max_k, embed_key=embed_key)
        return kept

    def _retrieve_with_debug_list(
        self,
        query: str,
        max_k: Optional[int] = None,
        debug_top_n: int = 3,
        embed_key: Optional[str] = None,
    ) -> tuple[List[RetrievedMemory], List[Dict[str, object]]]:
        """Same as :meth:`retrieve`, plus the top-N raw candidates as diagnostic dicts.

        Each debug entry is ``{id, title, weight, score, distance}``.
        Used by the per-sample logger so empty retrievals leave a paper trail.
        """
        kept, all_candidates = self._retrieve_internal(
            query, max_k=max_k, embed_key=embed_key,
        )
        debug: List[Dict[str, object]] = []
        for rm in all_candidates[:debug_top_n]:
            debug.append({
                "id": rm.memory.id,
                "title": rm.memory.title,
                "weight": round(rm.memory.weight, 4),
                "score": round(rm.score, 4),
                "distance": round(rm.distance, 4),
            })
        return kept, debug

    def retrieve_bundle(
        self,
        query: Optional[str],
        max_k: Optional[int] = None,
        embed_key: Optional[str] = None,
    ) -> RetrievedMemoryBundle:
        bundle, _ = self.retrieve_bundle_with_debug(
            query, max_k=max_k, embed_key=embed_key,
        )
        return bundle

    def retrieve_bundle_with_debug(
        self,
        query: Optional[str],
        max_k: Optional[int] = None,
        debug_top_n: int = 3,
        embed_key: Optional[str] = None,
    ) -> tuple[RetrievedMemoryBundle, Dict[str, object]]:
        if not query:
            return RetrievedMemoryBundle(), {
                "candidates": [],
                "store_count": self.count(),
            }
        kept, candidates_dbg = self._retrieve_with_debug_list(
            query,
            max_k=max_k,
            debug_top_n=debug_top_n,
            embed_key=embed_key,
        )
        return (
            RetrievedMemoryBundle(memories=kept),
            {"candidates": candidates_dbg, "store_count": self.count()},
        )

    def _retrieve_internal(
        self,
        query: str,
        max_k: Optional[int],
        embed_key: Optional[str] = None,
    ) -> tuple[List[RetrievedMemory], List[RetrievedMemory]]:
        """Retrieval body. Returns ``(kept, all_candidates)``.

        ``all_candidates`` is the full candidate list sorted by weighted
        score descending, so the diagnostic debug path can surface
        near-misses without a second Chroma query.

        Dual-key: ``embed_key`` (if set) drives the vector lookup
        distribution instead of the raw ``query``, keeping train/eval
        embedding symmetric without altering cell content.
        """
        cap = max_k or config.retrieval_max_k

        collection_count = self.collection.count()
        if collection_count == 0:
            return [], []

        # Fetch every cell (the flat pool is small) and rank in Python: the
        # weighted score combines Chroma distance with each cell's weight,
        # which Chroma cannot express in a query filter.
        query_text = embed_key if embed_key is not None else query
        results = self.collection.query(
            query_texts=[query_text],
            n_results=collection_count,
            include=["metadatas", "documents", "distances"],
        )

        if not results["documents"] or not results["documents"][0]:
            return [], []

        metadatas = results["metadatas"][0]
        distances = results["distances"][0] if results.get("distances") else None

        all_candidates: list[RetrievedMemory] = []
        for i, metadata in enumerate(metadatas):
            distance = distances[i] if distances else 0.0
            memory = self._parse_memory_from_metadata(metadata)
            if not memory:
                continue
            all_candidates.append(RetrievedMemory(memory=memory, distance=distance))

        all_candidates.sort(key=lambda rm: rm.score, reverse=True)
        return all_candidates[:cap], all_candidates

    def update_memory(
        self,
        memory_id: str,
        updated_memory: Memory,
        embed_key: Optional[str] = None,
    ) -> str:
        self.collection.delete(ids=[memory_id])
        updated_memory.id = memory_id
        return self.add_memory(updated_memory, embed_key=embed_key)

    def delete_memory(self, memory_id: str) -> None:
        """Hard-remove a memory row from the store."""
        self.collection.delete(ids=[memory_id])

    def get_memory_by_id(self, memory_id: str) -> Optional[Memory]:
        try:
            result = self.collection.get(ids=[memory_id], include=["metadatas"])
            if result["metadatas"]:
                return self._parse_memory_from_metadata(result["metadatas"][0])
        except Exception:
            pass
        return None

    def _parse_memory_from_metadata(self, metadata: dict) -> Optional[Memory]:
        memory_json = metadata.get("memory_json")
        if not memory_json:
            return None
        try:
            return Memory.model_validate_json(memory_json)
        except Exception as e:
            print(f"Warning: Failed to parse memory from metadata: {e}")
            return None

    def clear(self) -> None:
        self.client.delete_collection(name=self.collection_name)
        self.collection = self._open_collection()

    def count(self) -> int:
        return self.collection.count()

    def get_all_memories(self) -> List[Memory]:
        count = self.count()
        if count == 0:
            return []

        results = self.collection.get(include=["metadatas"])

        memories = []
        for metadata in results["metadatas"]:
            memory = self._parse_memory_from_metadata(metadata)
            if memory:
                memories.append(memory)

        return memories

