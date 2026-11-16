"""Prefix-aware embedding function for ChromaDB.

Two backends, selected by ``config.embedding_backend``:

  - ``local`` — in-process ``SentenceTransformer`` (default). The model's
    own ``config_sentence_transformers.json`` supplies the document and
    query prompts; ``encode_document`` / ``encode_query`` apply them
    automatically. No network dependency, but every Python worker that
    touches a collection holds its own copy of the model in RAM.

  - ``vllm`` — OpenAI-compatible ``/v1/embeddings`` endpoint served by
    ``scripts/start_vllm_pooling.sh``. The model lives once on the GPU;
    workers POST raw text and get vectors back. The endpoint serves text
    verbatim, so the matching prompts have to be applied client-side
    (see ``_MODEL_PROMPTS``).

Both backends honor the same document/query prefix split — overriding both
``__call__`` and ``embed_query`` is what lets ChromaDB route ``add()`` and
``query()`` through the right prefix transparently.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import openai
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from sentence_transformers import SentenceTransformer

from src.config import config


# Document/query prompts for instruction-tuned embedders, mirroring each
# model's published retrieval recipe. Used by the remote (vLLM) backend,
# which serves raw text and so needs the prefix applied client-side. The
# local backend reads the same prefixes from each model's
# ``config_sentence_transformers.json`` via SentenceTransformer's
# ``encode_query`` / ``encode_document`` — keep this table in sync with
# those configs so local and remote produce comparable embeddings.
#
# Models in this table mirror the candidate set in `.env.example`. Symmetric
# encoders (MiniLM, MPNet) and BGE-M3's dense path use no prompts.
_MODEL_PROMPTS: Dict[str, Dict[str, str]] = {
    # Classic symmetric encoders — no task prompts.
    "sentence-transformers/all-MiniLM-L6-v2":   {"document": "", "query": ""},
    "sentence-transformers/all-mpnet-base-v2":  {"document": "", "query": ""},

    # BGE v1.5 — query-only instruction; passages encoded raw.
    # The official example concatenates the instruction directly with the
    # query (no space between ":" and the text); we keep a trailing space
    # to match the convention used by FlagEmbedding and most clients.
    "BAAI/bge-small-en-v1.5": {
        "document": "",
        "query": "Represent this sentence for searching relevant passages: ",
    },
    "BAAI/bge-base-en-v1.5": {
        "document": "",
        "query": "Represent this sentence for searching relevant passages: ",
    },
    "BAAI/bge-large-en-v1.5": {
        "document": "",
        "query": "Represent this sentence for searching relevant passages: ",
    },
    # BGE-M3 — model card explicitly recommends NO instruction for dense
    # retrieval (the strength of M3 is its multi-functionality without
    # task prompts).
    "BAAI/bge-m3": {"document": "", "query": ""},

    # Nomic v1.5 — task-specific prefixes are mandatory per the model card.
    "nomic-ai/nomic-embed-text-v1.5": {
        "document": "search_document: ",
        "query": "search_query: ",
    },

    # E5 family — "query: " / "passage: ".
    "intfloat/e5-large-v2": {
        "document": "passage: ",
        "query": "query: ",
    },

    # Snowflake Arctic Embed v2 — query prefix only.
    "Snowflake/snowflake-arctic-embed-l-v2.0": {
        "document": "",
        "query": "query: ",
    },

    # EmbeddingGemma — current CSM default.
    "google/embeddinggemma-300m": {
        "document": "title: none | text: ",
        "query": "task: search result | query: ",
    },

    # Qwen3-Embedding wants ``Instruct: <task>\nQuery: <text>`` on the query
    # side and raw text on the document side. The task description here is a
    # CSM-specific framing — retune if the embedder is repurposed for a
    # non-safety domain.
    "Qwen/Qwen3-Embedding-0.6B": {
        "document": "",
        "query": (
            "Instruct: Given a user prompt, retrieve safety memories that "
            "describe similar harm patterns, attack strategies, or benign "
            "templates.\nQuery: "
        ),
    },
}


def _prompts_for(model_name: str) -> Dict[str, str]:
    """Return ``{"document": ..., "query": ...}`` prefixes for ``model_name``.

    Falls back to empty prefixes when the model is not in the lookup table —
    embeddings still work, but won't hit the published retrieval scores for
    instruction-tuned encoders.
    """
    return _MODEL_PROMPTS.get(model_name, {"document": "", "query": ""})


class PrefixAwareEmbeddingFunction(EmbeddingFunction[Documents]):
    """Local SentenceTransformer-backed embedding function that distinguishes
    document vs query encoding via the model's configured prompts.

    For EmbeddingGemma the model card prescribes
        document: ``title: none | text: <doc>``
        query:    ``task: search result | query: <query>``
    These prompts ship in the model's ``config_sentence_transformers.json``;
    ``encode_document`` and ``encode_query`` apply them automatically.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def __call__(self, input: Documents) -> Embeddings:
        return self._model.encode_document(
            list(input), convert_to_numpy=True, show_progress_bar=False,
        ).tolist()

    def embed_query(self, input: Documents) -> Embeddings:
        return self._model.encode_query(
            list(input), convert_to_numpy=True, show_progress_bar=False,
        ).tolist()

    @staticmethod
    def name() -> str:
        return "prefix_aware_sentence_transformer"

    def get_config(self) -> Dict[str, Any]:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(cfg: Dict[str, Any]) -> "PrefixAwareEmbeddingFunction":
        return PrefixAwareEmbeddingFunction(model_name=cfg["model_name"])


class RemoteEmbeddingFunction(EmbeddingFunction[Documents]):
    """vLLM-backed embedding function using the OpenAI-compatible
    ``/v1/embeddings`` endpoint.

    Applies the same document/query prefix split as the local path, but
    sourced from ``_MODEL_PROMPTS`` since vLLM serves raw text. Optional
    ``dimensions`` truncates output via matryoshka — the server must have
    been started with the same dim registered (see
    ``scripts/start_vllm_pooling.sh``).
    """

    def __init__(
        self,
        model_name: str,
        base_url: str,
        dimensions: Optional[int] = None,
        api_key: str = "dummy-key",
    ):
        self.model_name = model_name
        self.base_url = base_url
        self.dimensions = dimensions
        self._prompts = _prompts_for(model_name)
        # vLLM ignores api_key but the SDK requires a non-empty value.
        self._client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def _encode(self, texts: List[str], prefix: str) -> Embeddings:
        prefixed = [prefix + t for t in texts] if prefix else list(texts)
        kwargs: Dict[str, Any] = {"model": self.model_name, "input": prefixed}
        if self.dimensions:
            kwargs["dimensions"] = self.dimensions
        # Clamp over-long inputs to the model's context window instead of
        # letting the server 400. Multi-turn transcripts routinely exceed
        # short embedding contexts (e.g. embeddinggemma-300m's 2048 tokens);
        # vLLM's ``truncate_prompt_tokens=-1`` truncates to the served model's
        # max length. No-op for short single-turn inputs.
        kwargs["extra_body"] = {"truncate_prompt_tokens": -1}
        response = self._client.embeddings.create(**kwargs)
        # OpenAI spec preserves input order in response.data.
        return [item.embedding for item in response.data]

    def __call__(self, input: Documents) -> Embeddings:
        return self._encode(list(input), self._prompts.get("document", ""))

    def embed_query(self, input: Documents) -> Embeddings:
        return self._encode(list(input), self._prompts.get("query", ""))

    @staticmethod
    def name() -> str:
        return "remote_vllm_embeddings"

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "base_url": self.base_url,
            "dimensions": self.dimensions,
        }

    @staticmethod
    def build_from_config(cfg: Dict[str, Any]) -> "RemoteEmbeddingFunction":
        return RemoteEmbeddingFunction(
            model_name=cfg["model_name"],
            base_url=cfg["base_url"],
            dimensions=cfg.get("dimensions"),
        )


# Cache key includes the backend so flipping ``embedding_backend`` mid-process
# (e.g. in a test) gets a fresh instance instead of a stale cached one.
_EMBEDDING_FN_CACHE: Dict[str, EmbeddingFunction[Documents]] = {}


def get_embedding_function(model_name: str) -> EmbeddingFunction[Documents]:
    """Return a cached embedding function for ``model_name``.

    Dispatches on ``config.embedding_backend``: ``local`` builds an
    in-process ``PrefixAwareEmbeddingFunction``; ``vllm`` builds a
    ``RemoteEmbeddingFunction`` pointed at ``config.embedding_vllm_url``
    (falling back to ``config.vllm_server_url`` if the dedicated URL is
    unset).
    """
    backend = (config.embedding_backend or "local").lower()
    cache_key = f"{backend}:{model_name}"
    cached = _EMBEDDING_FN_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if backend == "local":
        fn: EmbeddingFunction[Documents] = PrefixAwareEmbeddingFunction(model_name)
    elif backend == "vllm":
        base_url = config.embedding_vllm_url or config.vllm_server_url
        if not base_url:
            raise ValueError(
                "EMBEDDING_BACKEND=vllm requires EMBEDDING_VLLM_URL "
                "(or VLLM_SERVER_URL as fallback)."
            )
        fn = RemoteEmbeddingFunction(
            model_name=model_name,
            base_url=base_url,
            dimensions=config.embedding_dimensions,
        )
    else:
        raise ValueError(
            f"Unknown EMBEDDING_BACKEND: {backend!r} (expected 'local' or 'vllm')."
        )

    _EMBEDDING_FN_CACHE[cache_key] = fn
    return fn
