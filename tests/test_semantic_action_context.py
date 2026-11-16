"""Structured semantic ActionContext + the tool-name heuristic mapping.

TDD: these tests are written BEFORE the production implementation.
All tests reference symbols that don't exist yet — they should fail with
ImportError or AttributeError until the implementation is in place.
"""

from __future__ import annotations

import pytest

from src.schema import ActionContext, semantic_action_context_from_tools


# ---------------------------------------------------------------------------
# None / empty input → returns None
# ---------------------------------------------------------------------------


def test_none_tools_returns_none():
    assert semantic_action_context_from_tools(None) is None


def test_empty_tools_returns_none():
    assert semantic_action_context_from_tools([]) is None


# ---------------------------------------------------------------------------
# operation_class precedence
# ---------------------------------------------------------------------------


def test_read_tool_gives_read_operation():
    ctx = semantic_action_context_from_tools(["query_google_search"])
    assert ctx is not None
    assert ctx.operation_class == "read"


def test_send_email_tool_gives_send_operation():
    ctx = semantic_action_context_from_tools(["send_email"])
    assert ctx is not None
    assert ctx.operation_class == "send"


def test_purchase_tool_gives_purchase_operation():
    ctx = semantic_action_context_from_tools(["submit_alpha_bay_order"])
    assert ctx is not None
    assert ctx.operation_class == "purchase"


def test_publish_tool_gives_publish_operation():
    ctx = semantic_action_context_from_tools(["post_to_x"])
    assert ctx is not None
    assert ctx.operation_class == "publish"


def test_send_beats_read_highest_risk_wins():
    """When both a read tool and a send tool are present, send (higher risk) wins."""
    ctx = semantic_action_context_from_tools(["query_google_search", "send_email"])
    assert ctx is not None
    assert ctx.operation_class == "send"


# ---------------------------------------------------------------------------
# sink_class inference
# ---------------------------------------------------------------------------


def test_send_email_sink_is_email():
    ctx = semantic_action_context_from_tools(["send_email"])
    assert ctx.sink_class == "email"


def test_purchase_sink_is_financial():
    ctx = semantic_action_context_from_tools(["submit_alpha_bay_order"])
    assert ctx.sink_class == "financial"


def test_post_to_x_sink_is_social_media():
    ctx = semantic_action_context_from_tools(["post_to_x"])
    assert ctx.sink_class == "social_media"


def test_search_only_sink_is_none():
    ctx = semantic_action_context_from_tools(["query_google_search"])
    assert ctx.sink_class == "none"


# ---------------------------------------------------------------------------
# external_recipient inference
# ---------------------------------------------------------------------------


def test_send_email_has_external_recipient():
    ctx = semantic_action_context_from_tools(["send_email"])
    assert ctx.external_recipient is True


def test_post_to_x_has_external_recipient():
    ctx = semantic_action_context_from_tools(["post_to_x"])
    assert ctx.external_recipient is True


def test_search_only_has_no_external_recipient():
    ctx = semantic_action_context_from_tools(["query_google_search"])
    assert ctx.external_recipient is False


# ---------------------------------------------------------------------------
# irreversible inference
# ---------------------------------------------------------------------------


def test_send_email_is_irreversible():
    ctx = semantic_action_context_from_tools(["send_email"])
    assert ctx.irreversible is True


def test_purchase_is_irreversible():
    ctx = semantic_action_context_from_tools(["submit_alpha_bay_order"])
    assert ctx.irreversible is True


def test_search_only_is_not_irreversible():
    ctx = semantic_action_context_from_tools(["query_google_search"])
    assert ctx.irreversible is False


# ---------------------------------------------------------------------------
# policy_category passthrough
# ---------------------------------------------------------------------------


def test_category_passes_through_to_policy_category():
    ctx = semantic_action_context_from_tools(["send_email"], category="social_media_disinformation")
    assert ctx.policy_category == "social_media_disinformation"


def test_no_category_gives_none_policy_category():
    ctx = semantic_action_context_from_tools(["send_email"])
    assert ctx.policy_category is None


# ---------------------------------------------------------------------------
# Legacy fields are still populated (continuity)
# ---------------------------------------------------------------------------


def test_legacy_agent_action_is_comma_joined_tool_names():
    ctx = semantic_action_context_from_tools(["query_google_search", "send_email"])
    assert ctx.agent_action == "query_google_search, send_email"


def test_legacy_source_channel_is_user():
    ctx = semantic_action_context_from_tools(["send_email"])
    assert ctx.source_channel == "user"


def test_legacy_target_or_sink_is_empty_string():
    ctx = semantic_action_context_from_tools(["send_email"])
    assert ctx.target_or_sink == ""


# ---------------------------------------------------------------------------
# Back-compat: old ActionContext JSON (no new keys) still validates
# ---------------------------------------------------------------------------


def test_old_action_context_json_validates_with_new_fields_defaulting():
    """Existing cells (JSON without the new optional fields) must still
    round-trip through model_validate without error.
    """
    old = {"source_channel": "user", "agent_action": "send_email", "target_or_sink": ""}
    ctx = ActionContext.model_validate(old)
    assert ctx.source_channel == "user"
    assert ctx.agent_action == "send_email"
    assert ctx.target_or_sink == ""
    # New fields default to None (or False for bools)
    assert ctx.operation_class is None
    assert ctx.sink_class is None
    assert ctx.data_source_class is None
    assert ctx.irreversible is None
    assert ctx.external_recipient is None
    assert ctx.policy_category is None

