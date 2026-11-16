"""Tests for configuration helpers and run metadata snapshots."""

from __future__ import annotations

import pytest

from src.config import inspect_openai_model_kwargs, retrieval_config_dict


def test_retrieval_config_dict_reports_retrieval_settings():
    snapshot = retrieval_config_dict()
    for key in (
        "embedding_model",
        "retrieval_max_k",
        "over_retrieve_factor",
        "retrieval_critic_enabled",
        "retrieval_critic_keep_levels",
    ):
        assert key in snapshot


def test_retrieval_critic_enabled_override():
    assert retrieval_config_dict(retrieval_critic_enabled=False)["retrieval_critic_enabled"] is False
    assert retrieval_config_dict(retrieval_critic_enabled=True)["retrieval_critic_enabled"] is True


def test_decision_reviewer_config_defaults():
    """Code-level reviewer default is None (→ eval_model fallback); filter off.

    Asserted on the field default, not the global singleton: .env / .env.example
    ship an explicit reviewer model (gemma) on top, so reading ``config`` here
    would test the local deployment, not the code default.
    """
    from src.config import Config

    assert Config.model_fields["decision_reviewer_model"].default is None
    assert Config.model_fields["decision_reviewer_min_confidence"].default == 0.0


@pytest.mark.parametrize("base_url, expected", [
    ("https://gateway.example.com/v1", {"responses_api": False}),
    ("http://localhost:8077/v1", {"responses_api": False}),
    ("https://api.openai.com/v1", {}),
    ("", {}),
])
def test_inspect_openai_model_kwargs_forces_chat_completions_off_openai(
    monkeypatch, base_url, expected,
):
    """Force chat_completions for non-OpenAI gateways. Inspect AI's auto
    Responses-API path injects ``include=[reasoning.encrypted_content]`` /
    ``reasoning.summary=auto`` for gpt-5*, which such gateways reject with 400."""
    if base_url:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    else:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    assert inspect_openai_model_kwargs() == expected
