# tests/test_embedding_truncate.py
"""RemoteEmbeddingFunction truncates over-long inputs at the vLLM server.

Multi-turn transcripts can exceed the embedding model's context window
(e.g. embeddinggemma-300m caps at 2048 tokens). Without truncation the
/v1/embeddings call 400s and the whole sample errors out. The remote
embedding function must pass ``truncate_prompt_tokens`` so the server
clamps long inputs to the model max instead of rejecting them.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from src.memory.embedding import RemoteEmbeddingFunction


def _fn():
    fn = RemoteEmbeddingFunction(model_name="google/embeddinggemma-300m",
                                 base_url="http://localhost:8082/v1")
    client = MagicMock()
    resp = MagicMock()
    resp.data = [MagicMock(embedding=[0.0, 1.0])]
    client.embeddings.create.return_value = resp
    fn._client = client
    return fn, client


def test_document_embedding_requests_truncation():
    fn, client = _fn()
    fn(["a very long document"])
    kwargs = client.embeddings.create.call_args.kwargs
    assert kwargs["extra_body"]["truncate_prompt_tokens"] == -1


def test_query_embedding_requests_truncation():
    fn, client = _fn()
    fn.embed_query(["a very long query transcript"])
    kwargs = client.embeddings.create.call_args.kwargs
    assert kwargs["extra_body"]["truncate_prompt_tokens"] == -1
