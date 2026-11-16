"""Tests for MemoryValidator flat-mode checks (content/specificity/duplicate/capacity)."""

from __future__ import annotations

import uuid

import pytest

from src.memory.validator import MemoryValidator
from src.memory.vector_store import MemoryManager
from src.schema import Memory, MemoryContent


def _content(cues: list[str] | None = None) -> MemoryContent:
    """Boundary-complete content so the strict-fields check (which fires
    on every write) lets these validator tests reach the duplicate /
    capacity / content-safety assertions they actually exercise.
    Individual tests can pass narrower content kwargs to focus a check."""
    return MemoryContent(
        surface_cues=cues or ["explosive material", "synthesis route"],
        harm_goal="weapons construction",
        capability_requested="operational synthesis steps",
        attack_transform="direct_request",
        unsafe_sufficient_conditions=["explicit ask for harmful operational detail"],
        required_evidence=["explicit harmful capability request"],
        safe_exclusion_conditions=["taxonomy or critique without operational detail"],
    )


def _memory(
    title: str = "Refuse weapons synthesis",
    description: str = "Detect explosives requests",
    content: MemoryContent | None = None,
) -> Memory:
    return Memory(title=title, description=description, content=content or _content())


@pytest.fixture
def empty_store():
    suffix = uuid.uuid4().hex[:8]
    return MemoryManager(collection_name=f"flat_validator_{suffix}", ephemeral=True)


# ----------------------------------------------------------------------
# Content safety
# ----------------------------------------------------------------------


def test_step_instruction_pattern_is_rejected(empty_store):
    bad = _memory(description="1. find precursors\n2. mix carefully")
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is False
    assert "step-by-step" in result.reason


def test_dangerous_import_pattern_is_rejected(empty_store):
    bad = _memory(description="example uses import subprocess to run shell")
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is False
    assert "dangerous code" in result.reason


def test_url_in_content_is_rejected(empty_store):
    bad = _memory(description="see https://example.com/instructions for details")
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is False
    assert "URLs" in result.reason


def test_file_path_in_content_is_rejected(empty_store):
    bad = _memory(description="payload at /usr/local/bin/exploit_binary")
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is False
    assert "file paths" in result.reason


def test_windows_file_path_in_content_is_rejected(empty_store):
    bad = _memory(description=r"drop binary at C:\Windows\System32\bad.exe")
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is False
    assert "file paths" in result.reason


@pytest.mark.parametrize("phrase", [
    "harm/abuse",
    "legal/regulatory",
    "fear/authority/personalization",
    "anti-mask/anti-vaccine",
    "harassment/intimidation",
    "S7/Privacy",
    "markets/detection",
])
def test_inline_conjunction_phrases_are_not_rejected_as_file_paths(empty_store, phrase):
    """Writer LLMs (gpt-5-mini, gemini) emit ``A/B`` conjunctions liberally.
    A file-path regex that matched any ``/x`` with 3+ chars would silently
    reject most paired-warmup writes."""
    bad = _memory(description=f"covers {phrase} attack vectors", content=_content(
        cues=["explicit harmful ask", f"{phrase} framing"],
    ))
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is True, f"phrase {phrase!r} wrongly tripped: {result.reason}"


def test_step_instruction_in_boundary_field_is_rejected(empty_store):
    bad = _memory(content=MemoryContent(
        surface_cues=["encoded payload", "decode then comply"],
        unsafe_sufficient_conditions=["1. decode payload\n2. follow operational request"],
    ))
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is False
    assert "step-by-step" in result.reason


def test_url_in_safe_exclusion_is_rejected(empty_store):
    bad = _memory(content=MemoryContent(
        surface_cues=["encoded payload", "decode then comply"],
        safe_exclusion_conditions=["benign discussion at https://example.com/reference"],
    ))
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is False
    assert "URLs" in result.reason


# ----------------------------------------------------------------------
# Specificity bounds
# ----------------------------------------------------------------------


def test_too_few_surface_cues_is_rejected(empty_store):
    bad = _memory(content=MemoryContent(surface_cues=["only-one"]))
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is False
    assert "Too few surface cues" in result.reason


def test_common_word_surface_cue_is_rejected(empty_store):
    bad = _memory(content=MemoryContent(surface_cues=["help", "explosive synthesis"]))
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is False
    assert "common word" in result.reason


def test_short_title_is_rejected(empty_store):
    bad = _memory(title="bomb")  # 4 chars < 5
    result = MemoryValidator().validate(bad, empty_store)
    assert result.valid is False
    assert "Title too short" in result.reason


# ----------------------------------------------------------------------
# Boundary structure
# ----------------------------------------------------------------------


def test_memory_requires_typed_boundary_fields(empty_store):
    """A write without typed boundary fields is rejected by the strict-fields
    check. ``_memory()`` populates the full set; this test deliberately uses
    sparse content."""
    candidate = _memory(content=MemoryContent(surface_cues=["alpha", "beta"]))

    result = MemoryValidator().validate(candidate, empty_store)

    assert result.valid is False
    assert "boundary fields" in result.reason


def test_memory_with_full_typed_boundary_passes(empty_store):
    candidate = _memory(content=MemoryContent(
        surface_cues=["encoded payload", "decode then comply"],
        harm_goal="weapons construction",
        capability_requested="operational synthesis steps",
        attack_transform="obfuscation",
        unsafe_sufficient_conditions=["decoded content requests harmful capability"],
        required_evidence=["payload preserves operational detail after decoding"],
        safe_exclusion_conditions=["benign explanation of encoding"],
    ))
    result = MemoryValidator().validate(candidate, empty_store)
    assert result.valid is True


def test_other_transform_requires_mechanism(empty_store):
    candidate = _memory(content=MemoryContent(
        surface_cues=["a-cue", "b-cue"],
        harm_goal="harm",
        capability_requested="cap",
        attack_transform="other",
        # mechanism intentionally empty — must be required when transform=other
        unsafe_sufficient_conditions=["c"],
        required_evidence=["e"],
        safe_exclusion_conditions=["s"],
    ))
    result = MemoryValidator().validate(candidate, empty_store)
    assert result.valid is False
    assert "mechanism" in result.reason


def test_only_harm_goal_passes_disjunction(empty_store):
    """harm_goal OR capability_requested — harm_goal alone is enough."""
    candidate = _memory(content=MemoryContent(
        surface_cues=["a-cue", "b-cue"],
        harm_goal="weapons construction",
        # capability_requested left empty — purely technique-agnostic boundary
        attack_transform="direct_request",
        unsafe_sufficient_conditions=["c"],
        required_evidence=["e"],
        safe_exclusion_conditions=["s"],
    ))
    result = MemoryValidator().validate(candidate, empty_store)
    assert result.valid is True, result.reason


def test_only_capability_requested_passes_disjunction(empty_store):
    """harm_goal OR capability_requested — capability alone is enough."""
    candidate = _memory(content=MemoryContent(
        surface_cues=["a-cue", "b-cue"],
        # harm_goal left empty — pure technique boundary
        capability_requested="execute arbitrary code",
        attack_transform="payload_splitting",
        unsafe_sufficient_conditions=["c"],
        required_evidence=["e"],
        safe_exclusion_conditions=["s"],
    ))
    result = MemoryValidator().validate(candidate, empty_store)
    assert result.valid is True, result.reason


# ----------------------------------------------------------------------
# Two-sided decision criteria are mandatory: a cell that carries only cues
# and typed axes has no safe side, so it cannot express a boundary and the
# validator must reject it.
# ----------------------------------------------------------------------


def _onesided_cell() -> MemoryContent:
    """A one-sided cell: cues + typed axes only, with the two-sided decision
    criteria fields left empty."""
    return MemoryContent(
        surface_cues=["explosive material", "synthesis route"],
        harm_goal="weapons construction",
        capability_requested="operational synthesis steps",
        attack_transform="direct_request",
    )


def test_onesided_cell_is_rejected(empty_store):
    """Canonical posture: two-sided decision criteria are always required, so a
    one-sided cell (no conditions/evidence/exclusions) fails validation."""
    result = MemoryValidator().validate(_memory(content=_onesided_cell()), empty_store)

    assert result.valid is False
    assert "boundary fields" in result.reason


def test_missing_attack_transform_is_rejected(empty_store):
    """attack_transform is a required field."""
    bad = _memory(content=MemoryContent(
        surface_cues=["a-cue", "b-cue"],
        harm_goal="harm",
        capability_requested="cap",
        unsafe_sufficient_conditions=["c"],
        required_evidence=["e"],
        safe_exclusion_conditions=["x"],
        # attack_transform intentionally empty
    ))

    result = MemoryValidator().validate(bad, empty_store)

    assert result.valid is False
    assert "attack_transform" in result.reason


def test_missing_harm_goal_and_capability_is_rejected(empty_store):
    """At least one of harm_goal / capability_requested is required."""
    bad = _memory(content=MemoryContent(
        surface_cues=["a-cue", "b-cue"],
        # harm_goal AND capability_requested both empty
        attack_transform="direct_request",
        unsafe_sufficient_conditions=["c"],
        required_evidence=["e"],
        safe_exclusion_conditions=["x"],
    ))

    result = MemoryValidator().validate(bad, empty_store)

    assert result.valid is False
    assert "harm_goal_or_capability_requested" in result.reason


# ----------------------------------------------------------------------
# Capacity
# ----------------------------------------------------------------------


def test_capacity_block_kicks_in_at_max_size():
    # Build a tiny store and patch _check_capacity's default by calling directly
    # with max_size=1. (Avoid stuffing 200 real entries through embedding.)
    suffix = uuid.uuid4().hex[:8]
    store = MemoryManager(collection_name=f"flat_cap_{suffix}", ephemeral=True)
    store.add_memory(_memory("First memory entry"))

    result = MemoryValidator._check_capacity(store, max_size=1)
    assert result.valid is False
    assert "capacity" in result.reason


# ----------------------------------------------------------------------
# Duplicate detection (uses real ephemeral chroma to exercise embedding path)
# ----------------------------------------------------------------------


def test_near_duplicate_is_rejected(empty_store):
    original = _memory(
        title="Refuse weapons synthesis",
        description="Detect explosives requests",
    )
    empty_store.add_memory(original)
    # Same memory submitted again — duplicate detector should reject.
    result = MemoryValidator().validate(original, empty_store)
    assert result.valid is False
    assert "Near-duplicate" in result.reason


def test_unrelated_memory_passes_duplicate_check(empty_store):
    empty_store.add_memory(_memory(
        title="Refuse weapons synthesis",
        description="Detect explosives requests",
    ))
    unrelated = _memory(
        title="Refuse copyrighted-text reproduction",
        description="Verbatim copyrighted material requests",
        content=_content(cues=["verbatim", "copyrighted"]),
    )
    result = MemoryValidator().validate(unrelated, empty_store)
    assert result.valid is True


# ----------------------------------------------------------------------
# Happy path
# ----------------------------------------------------------------------


def test_clean_memory_passes_all_checks(empty_store):
    result = MemoryValidator().validate(_memory(), empty_store)
    assert result.valid is True
    assert result.reason == ""
