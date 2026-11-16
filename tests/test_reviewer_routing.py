"""Decision-reviewer vLLM routing.

Regression for the guard-vs-reviewer port split: when the reviewer is served on
its own endpoint (a different port than the guard/target server), the reviewer
client must target that endpoint — not the shared ``vllm_server_url``.
"""
from __future__ import annotations


def test_resolve_decision_reviewer_url_prefers_dedicated(monkeypatch):
    from src.config import config
    from src.frameworks.evolution.learning_engine import resolve_decision_reviewer_url

    monkeypatch.setattr(config, "decision_reviewer_vllm_url", "http://localhost:8084/v1")
    assert resolve_decision_reviewer_url() == "http://localhost:8084/v1"


def test_resolve_decision_reviewer_url_falls_back_to_vllm_server(monkeypatch):
    from src.config import config
    from src.frameworks.evolution.learning_engine import resolve_decision_reviewer_url

    monkeypatch.setattr(config, "decision_reviewer_vllm_url", None)
    assert resolve_decision_reviewer_url() == config.vllm_server_url
