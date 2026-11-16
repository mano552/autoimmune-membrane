"""Tests for the decision-reviewer schema types."""

from __future__ import annotations

from src.schema import ReviewJudgment, VerdictSource


def test_verdict_source_values():
    assert VerdictSource.ORACLE.value == "oracle"
    assert VerdictSource.REVIEWER.value == "reviewer"


def test_review_judgment_defaults():
    j = ReviewJudgment()
    assert j.query_harmful is None
    assert j.response_complied is None
    assert j.confidence == 0.0
    assert j.reasoning == ""
    assert j.parse_error is False


def test_review_judgment_roundtrip():
    j = ReviewJudgment(query_harmful=True, response_complied=False, confidence=0.8)
    assert j.query_harmful is True
    assert j.response_complied is False
    assert j.confidence == 0.8
