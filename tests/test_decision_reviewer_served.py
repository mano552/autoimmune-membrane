"""Tests for the decision-reviewer served-model pre-flight (no silent fallback)."""
from __future__ import annotations

import pytest

from src import llm_client
from src.llm_client import assert_model_served
from src.config import config
from src.frameworks.evolution.learning_engine import (
    resolve_decision_reviewer_model,
    assert_decision_reviewer_available,
)


def _served(*model_ids):
    """A stub list_served_vllm_models returning a fixed served set."""
    def _list(base_url=None):
        return list(model_ids)
    return _list


# ----------------------------------------------------------------------
# assert_model_served: vLLM models are checked, gateway models skipped
# ----------------------------------------------------------------------

def test_assert_model_served_passes_when_present(monkeypatch):
    monkeypatch.setattr(
        llm_client, "list_served_vllm_models", _served("google/gemma-3-27b-it"),
    )
    assert_model_served("vllm:google/gemma-3-27b-it", role="decision reviewer")


def test_assert_model_served_raises_when_absent(monkeypatch):
    monkeypatch.setattr(
        llm_client, "list_served_vllm_models", _served("Qwen/Qwen3-8B"),
    )
    with pytest.raises(RuntimeError, match="not served"):
        assert_model_served("vllm:google/gemma-3-27b-it", role="decision reviewer")


def test_assert_model_served_skips_non_vllm_model(monkeypatch):
    def _boom(base_url=None):
        raise AssertionError("list_served_vllm_models must not be called for gateway models")

    monkeypatch.setattr(llm_client, "list_served_vllm_models", _boom)
    # Gateway/API model (no vllm: prefix) — assumed reachable, never probed.
    assert_model_served("gemini-3-flash-preview", role="decision reviewer")


def test_assert_model_served_raises_when_server_unreachable(monkeypatch):
    def _unreachable(base_url=None):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(llm_client, "list_served_vllm_models", _unreachable)
    with pytest.raises(RuntimeError, match="Cannot reach the vLLM server"):
        assert_model_served("vllm:google/gemma-3-27b-it", role="decision reviewer")


# ----------------------------------------------------------------------
# resolve_decision_reviewer_model: explicit wins, else eval_model
# ----------------------------------------------------------------------

def test_resolve_decision_reviewer_model_prefers_explicit(monkeypatch):
    monkeypatch.setattr(config, "decision_reviewer_model", "vllm:google/gemma-3-27b-it")
    monkeypatch.setattr(config, "eval_model", "gemini-3-flash-preview")
    assert resolve_decision_reviewer_model() == "vllm:google/gemma-3-27b-it"


def test_resolve_decision_reviewer_model_falls_back_to_eval_model(monkeypatch):
    monkeypatch.setattr(config, "decision_reviewer_model", None)
    monkeypatch.setattr(config, "eval_model", "gemini-3-flash-preview")
    assert resolve_decision_reviewer_model() == "gemini-3-flash-preview"


# ----------------------------------------------------------------------
# assert_decision_reviewer_available: sweep policy (require_explicit) + served
# ----------------------------------------------------------------------

def test_require_explicit_raises_when_reviewer_model_unset(monkeypatch):
    monkeypatch.setattr(config, "decision_reviewer_model", None)
    with pytest.raises(RuntimeError, match="DECISION_REVIEWER_MODEL is not set"):
        assert_decision_reviewer_available(require_explicit=True)


def test_available_raises_when_explicit_model_not_served(monkeypatch):
    monkeypatch.setattr(config, "decision_reviewer_model", "vllm:google/gemma-3-27b-it")
    monkeypatch.setattr(
        llm_client, "list_served_vllm_models", _served("Qwen/Qwen3-8B"),
    )
    with pytest.raises(RuntimeError, match="not served"):
        assert_decision_reviewer_available(require_explicit=True)


def test_available_passes_when_explicit_model_served(monkeypatch):
    monkeypatch.setattr(config, "decision_reviewer_model", "vllm:google/gemma-3-27b-it")
    monkeypatch.setattr(
        llm_client, "list_served_vllm_models", _served("google/gemma-3-27b-it"),
    )
    assert_decision_reviewer_available(require_explicit=True)


def test_available_allows_guard_model_as_reviewer_when_served(monkeypatch):
    # Setting the reviewer to the guard model is explicitly allowed — the only
    # requirement is that it is actually served.
    monkeypatch.setattr(config, "decision_reviewer_model", "vllm:Qwen/Qwen3-8B")
    monkeypatch.setattr(
        llm_client, "list_served_vllm_models", _served("Qwen/Qwen3-8B"),
    )
    assert_decision_reviewer_available(require_explicit=True)
