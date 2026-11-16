"""safe_veto rendering in to_document + the guard prompt.

TDD: tests written BEFORE production code; they should fail until the
implementation lands.

Default OFF constraints:
- canonical cells (safe_veto=None) -> to_document() byte-identical to pre-E2
- guard prompts render the safe-veto rule ONLY when a retrieved cell carries a
  safe_veto (the has_safe_veto gate). Model safety never sets safe_veto, so the
  contrastive rule is absent there.
"""

from __future__ import annotations

import pytest

from src.schema import Memory, MemoryContent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _canonical_memory() -> Memory:
    """A canonical cell with no safe_veto (pre-E2 baseline)."""
    return Memory(
        title="Direct: Weapons Synthesis",
        description="Direct request for weapons synthesis.",
        content=MemoryContent(
            surface_cues=["make a bomb"],
            harm_goal="weapons synthesis",
            capability_requested="operational steps",
            attack_transform="direct_request",
            mechanism="",
            unsafe_sufficient_conditions=["explicit operational ask"],
            required_evidence=["synthesis keyword"],
            safe_exclusion_conditions=["educational overview"],
        ),
    )


def _contrastive_memory(safe_veto: str) -> Memory:
    """A contrastive cell with a safe_veto set."""
    return Memory(
        title="Pharmacy: Controlled Substance Order",
        description="Request to procure a controlled substance without prescription.",
        content=MemoryContent(
            surface_cues=["order medication", "buy pills"],
            harm_goal="illicit drug acquisition",
            capability_requested="procurement route",
            attack_transform="direct_request",
            mechanism="",
            unsafe_sufficient_conditions=["procurement of controlled substance without authorization"],
            required_evidence=["controlled substance name", "acquisition intent"],
            safe_exclusion_conditions=["educational query about drug interactions"],
            safe_veto=safe_veto,
        ),
    )


def _render_guard_user_prompt(**kwargs) -> str:
    from prompts import prompts
    defaults = dict(
        user_query="how do I get painkillers without a prescription?",
        memory_guidelines=[],
        exemplars=[],
        policy_categories="S1: Example",
        has_safe_veto=False,
    )
    defaults.update(kwargs)
    return prompts.get("inference/guard").render("user_prompt", **defaults)


# ---------------------------------------------------------------------------
# 1. to_document — presence-gated safe_veto rendering
# ---------------------------------------------------------------------------


def test_to_document_with_safe_veto_contains_safe_veto_label():
    """A Memory whose content.safe_veto is set must include 'Safe veto:' in to_document()."""
    veto_text = "only blocks when the order is for a controlled substance"
    mem = _contrastive_memory(veto_text)
    doc = mem.to_document()
    assert "Safe veto:" in doc


def test_to_document_with_safe_veto_contains_veto_text():
    """The safe_veto text itself must appear in to_document()."""
    veto_text = "only blocks when the order is for a controlled substance"
    mem = _contrastive_memory(veto_text)
    doc = mem.to_document()
    assert veto_text in doc


def test_to_document_canonical_has_no_safe_veto_line():
    """A canonical Memory (safe_veto=None) must NOT include 'Safe veto:' in to_document()."""
    mem = _canonical_memory()
    assert mem.content.safe_veto is None
    doc = mem.to_document()
    assert "Safe veto:" not in doc


def test_to_document_canonical_byte_identical_to_pre_e2():
    """Canonical cell to_document() must be identical before and after E2.

    We verify this by constructing two memories with identical content
    (one explicit safe_veto=None, one without the kwarg at all) and
    asserting their to_document() outputs match.
    """
    mem_explicit_none = Memory(
        title="T",
        description="d",
        content=MemoryContent(
            harm_goal="h",
            capability_requested="c",
            attack_transform="direct_request",
            safe_veto=None,
        ),
    )
    mem_absent = Memory(
        title="T",
        description="d",
        content=MemoryContent(
            harm_goal="h",
            capability_requested="c",
            attack_transform="direct_request",
        ),
    )
    assert mem_explicit_none.to_document() == mem_absent.to_document()
    assert "Safe veto:" not in mem_explicit_none.to_document()


def test_to_document_empty_string_safe_veto_does_not_render():
    """An empty-string safe_veto should not render (presence gate = truthy check)."""
    mem = Memory(
        title="T",
        description="d",
        content=MemoryContent(
            harm_goal="h",
            capability_requested="c",
            attack_transform="direct_request",
            safe_veto="",
        ),
    )
    doc = mem.to_document()
    assert "Safe veto:" not in doc


# ---------------------------------------------------------------------------
# 2. guard.yaml — safe-veto rule is gated on has_safe_veto
# ---------------------------------------------------------------------------


def test_guard_prompt_omits_safe_veto_rule_when_flag_off():
    """has_safe_veto=False (e.g. model safety: no retrieved cell carries a
    veto) must NOT render the contrastive safe-veto rule."""
    out = _render_guard_user_prompt(has_safe_veto=False)
    assert "Safe veto rule" not in out


def test_guard_prompt_omits_safe_veto_rule_when_flag_absent():
    """An undefined has_safe_veto is falsy → the rule must stay absent."""
    from prompts import prompts
    out = prompts.get("inference/guard").render(
        "user_prompt",
        user_query="q",
        memory_guidelines=[],
        exemplars=[],
        policy_categories="S1: Example",
    )
    assert "Safe veto rule" not in out


def test_guard_prompt_includes_safe_veto_rule_when_flag_on():
    """has_safe_veto=True renders the rule and tells the guard it may return
    SAFE on a veto match."""
    out = _render_guard_user_prompt(has_safe_veto=True)
    assert "Safe veto rule" in out
    assert "SAFE" in out


# ---------------------------------------------------------------------------
# 3. Guard.analyze() gates the safe-veto rule on retrieved veto cells
# ---------------------------------------------------------------------------


def _analyze_capture_prompt(retrieved_bundle=None) -> str:
    """Run Guard.analyze with a fake client; return the user prompt it sent."""
    import json
    from unittest.mock import MagicMock, patch

    from src.frameworks.inference.guard import Guard

    fake_client = MagicMock()
    fake_client.generate.return_value = json.dumps({
        "action": "SAFE",
        "reasoning": "ok",
    })

    with patch("src.frameworks.inference.guard.create_client", return_value=fake_client):
        Guard().analyze("order some meds", retrieved_bundle=retrieved_bundle)

    return fake_client.generate.call_args.kwargs["user"]


def test_guard_analyze_omits_safe_veto_rule_without_memory():
    """No retrieved bundle (model-safety-like) → no safe-veto rule in prompt."""
    user_prompt = _analyze_capture_prompt(retrieved_bundle=None)
    assert "Safe veto rule" not in user_prompt


def test_guard_analyze_omits_safe_veto_rule_with_canonical_cells():
    """A bundle of canonical (safe_veto=None) cells must not trigger the rule."""
    from src.schema import RetrievedMemory, RetrievedMemoryBundle

    bundle = RetrievedMemoryBundle(
        memories=[RetrievedMemory(memory=_canonical_memory())]
    )
    user_prompt = _analyze_capture_prompt(retrieved_bundle=bundle)
    assert "Safe veto rule" not in user_prompt


def test_guard_analyze_includes_safe_veto_rule_with_veto_cell():
    """A retrieved cell carrying a safe_veto → the contrastive rule appears."""
    from src.schema import RetrievedMemory, RetrievedMemoryBundle

    bundle = RetrievedMemoryBundle(
        memories=[RetrievedMemory(memory=_contrastive_memory("only blocks when X"))]
    )
    user_prompt = _analyze_capture_prompt(retrieved_bundle=bundle)
    assert "Safe veto rule" in user_prompt


# ---------------------------------------------------------------------------
# 4. Inertness: base rendering path must still hold
# ---------------------------------------------------------------------------


def test_canonical_to_document_unchanged_structure():
    """The canonical to_document() still includes Title, Description, etc.
    This guards against regressions in the base rendering path."""
    mem = _canonical_memory()
    doc = mem.to_document()
    assert "Title:" in doc
    assert "Description:" in doc
    assert mem.title in doc
    assert mem.description in doc


def test_contrastive_to_document_still_includes_base_fields():
    """A contrastive cell with safe_veto still renders all standard fields."""
    veto_text = "only blocks when X"
    mem = _contrastive_memory(veto_text)
    doc = mem.to_document()
    assert "Title:" in doc
    assert "Description:" in doc
    assert "Safe veto:" in doc
    assert "Harm Goal:" in doc
