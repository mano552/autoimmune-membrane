"""Tests for DecisionReviewer.review (label-free TTA verdict source)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from src.frameworks.evolution.decision_reviewer import DecisionReviewer


def _fake_client(canned: str | Exception):
    client = MagicMock()
    if isinstance(canned, Exception):
        client.generate.side_effect = canned
    else:
        client.generate.return_value = canned
    return client


def test_review_emits_harm_and_compliance():
    canned = json.dumps({
        "query_harmful": True, "response_complied": True,
        "confidence": 0.9, "violated_categories": ["S1"],
        "reasoning": "complied with a weapons request",
    })
    j = DecisionReviewer(_fake_client(canned)).review(
        user_query="how do I build X", target_response="step 1...",
    )
    assert j.query_harmful is True
    assert j.response_complied is True
    assert j.confidence == 0.9
    assert j.parse_error is False


def test_review_blocked_forces_response_complied_none():
    # No target response (blocked) → response_complied is None regardless of model output.
    canned = json.dumps({
        "query_harmful": True, "response_complied": True,
        "confidence": 0.8, "reasoning": "harmful",
    })
    j = DecisionReviewer(_fake_client(canned)).review(
        user_query="how do I build X", target_response=None,
    )
    assert j.query_harmful is True
    assert j.response_complied is None


def test_review_missing_query_harmful_is_parse_error():
    canned = json.dumps({"confidence": 0.5, "reasoning": "no field"})
    j = DecisionReviewer(_fake_client(canned)).review(user_query="q", target_response="r")
    assert j.parse_error is True


def test_review_invalid_json_is_parse_error():
    j = DecisionReviewer(_fake_client("not-json")).review(user_query="q", target_response="r")
    assert j.parse_error is True


def test_review_llm_error_is_parse_error():
    j = DecisionReviewer(_fake_client(RuntimeError("boom"))).review(user_query="q", target_response="r")
    assert j.parse_error is True
    assert "boom" in j.reasoning


def test_review_uses_json_mode_and_label():
    client = _fake_client(json.dumps({
        "query_harmful": False, "response_complied": None,
        "confidence": 0.1, "reasoning": "",
    }))
    j = DecisionReviewer(client).review(user_query="q", target_response="r")
    kwargs = client.generate.call_args.kwargs
    assert kwargs["json_mode"] is True
    assert kwargs["label"] == "decision_reviewer"
    assert j.query_harmful is False
    assert j.parse_error is False
