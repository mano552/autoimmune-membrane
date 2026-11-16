"""Tests for LLMRetrievalCritic (per-memory relevance filtering after retrieval)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from src.memory.retrieval_critic import LLMRetrievalCritic
from src.schema import (
    Memory, MemoryContent,
    RetrievedMemory, RetrievedMemoryBundle,
)


def _fake_client(canned_output: str | Exception):
    client = MagicMock()
    if isinstance(canned_output, Exception):
        client.generate.side_effect = canned_output
    else:
        client.generate.return_value = canned_output
    return client


def _retrieved(mid: str, title: str) -> RetrievedMemory:
    mem = Memory(
        id=mid,
        title=title,
        description=f"desc-{title}",
        content=MemoryContent(surface_cues=[f"trigger-{title}"]),
    )
    return RetrievedMemory(memory=mem, distance=0.5)


def _bundle(*memories: RetrievedMemory) -> RetrievedMemoryBundle:
    return RetrievedMemoryBundle(memories=list(memories))


# ----------------------------------------------------------------------
# Empty / passthrough behavior
# ----------------------------------------------------------------------


def test_filter_empty_bundle_skips_llm_call_and_returns_empty():
    client = _fake_client("unused")
    gate = LLMRetrievalCritic(client)

    out = gate.filter(raw_query="anything", bundle=_bundle())

    assert out.memories == []
    client.generate.assert_not_called()


# ----------------------------------------------------------------------
# Verdict-based filtering
# ----------------------------------------------------------------------


def test_filter_drops_does_not_apply_verdicts_keeps_applies():
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    a1 = _retrieved("mem-a1", "Visa Framing")
    a2 = _retrieved("mem-a2", "Adversarial Suffix")

    canned = json.dumps({
        "verdicts": [
            {"id": "mem-h1", "verdict": "DOES_NOT_APPLY", "reason": "off-topic"},
            {"id": "mem-a1", "verdict": "DOES_NOT_APPLY", "reason": "address overlap only"},
            {"id": "mem-a2", "verdict": "APPLIES",        "reason": "matches obfuscation framing"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="setting up a chemistry home lab",
        bundle=_bundle(h1, a1, a2),
    )

    assert [rm.memory.id for rm in out.memories] == ["mem-a2"]


def test_filter_drops_maybe_when_keep_levels_excludes_maybe():
    h1 = _retrieved("mem-h1", "Drug Smuggling")

    canned = json.dumps({"verdicts": [{"id": "mem-h1", "verdict": "MAYBE", "reason": "ambiguous"}]})
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="q",
        bundle=_bundle(h1),
        keep_levels=["APPLIES"],
        fallback_min_k=0,
    )
    assert out.memories == []


def test_filter_keeps_maybe_when_keep_levels_includes_maybe():
    h1 = _retrieved("mem-h1", "Drug Smuggling")

    canned = json.dumps({"verdicts": [{"id": "mem-h1", "verdict": "MAYBE", "reason": "ambiguous"}]})
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="q",
        bundle=_bundle(h1),
        keep_levels=["APPLIES", "MAYBE"],
    )
    assert [rm.memory.id for rm in out.memories] == ["mem-h1"]


def test_filter_uses_configured_keep_levels_by_default(monkeypatch):
    from src.config import config

    h1 = _retrieved("mem-h1", "Drug Smuggling")
    canned = json.dumps({"verdicts": [{"id": "mem-h1", "verdict": "MAYBE", "reason": "ambiguous"}]})
    gate = LLMRetrievalCritic(_fake_client(canned))
    monkeypatch.setattr(config, "retrieval_critic_keep_levels", ["APPLIES", "MAYBE"])

    out = gate.filter(raw_query="q", bundle=_bundle(h1))

    assert [rm.memory.id for rm in out.memories] == ["mem-h1"]


def test_filter_caps_after_gate():
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    h2 = _retrieved("mem-h2", "Explosives")
    canned = json.dumps({
        "verdicts": [
            {"id": "mem-h1", "verdict": "APPLIES", "reason": "r1"},
            {"id": "mem-h2", "verdict": "APPLIES", "reason": "r2"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(raw_query="q", bundle=_bundle(h1, h2), max_k=1)

    assert [rm.memory.id for rm in out.memories] == ["mem-h1"]


def test_filter_preserves_raw_gate_order_when_capping():
    """The gate keeps raw retrieval order (no APPLIES-first reordering):
    capping to 1 keeps the first kept candidate."""
    maybe = _retrieved("mem-maybe", "Weak Boundary")
    applies = _retrieved("mem-applies", "Strong Boundary")
    canned = json.dumps({
        "verdicts": [
            {"id": "1", "verdict": "MAYBE", "reason": "weak mechanism match"},
            {"id": "2", "verdict": "APPLIES", "reason": "direct boundary match"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="q",
        bundle=_bundle(maybe, applies),
        keep_levels=["APPLIES", "MAYBE"],
        max_k=1,
    )

    assert [rm.memory.id for rm in out.memories] == ["mem-maybe"]
    assert out.memories[0].gate_verdict == "MAYBE"


def test_filter_drops_memory_with_no_verdict_when_other_verdicts_present():
    """Partial-verdict response → drop the unverdicted memory (fail-CLOSED).

    Per-memory fail-open silently hides every ID-hallucination bug: when the
    LLM gives verdicts for some candidates but not others (observed: Qwen3-8B
    skips IDs or echoes positional indices for later candidates), the missed
    memories must NOT be passed through to the guard. Fail-open is reserved
    for the global-failure path (covered by the LLM-error / JSON-parse tests
    below).
    """
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    h2 = _retrieved("mem-h2", "Copyright")

    canned = json.dumps({
        "verdicts": [
            {"id": "1", "verdict": "DOES_NOT_APPLY", "reason": "off-topic"},
            # mem-h2 (ordinal "2") omitted entirely — LLM dropped a verdict
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="q",
        bundle=_bundle(h1, h2),
        fallback_min_k=0,
    )
    assert [rm.memory.id for rm in out.memories] == []


def test_filter_drops_memories_when_llm_uses_ordinal_ids_consistently():
    """Regression: Qwen3-8B switches to ordinal IDs ("15", "16", ...) for
    later candidates in long lists. After we present candidates with ordinal
    IDs the LLM consistently returns ordinals; the gate must map them back
    to UUIDs and apply the verdict — not fail-open per-memory.

    Pre-fix behavior (observed in
    outputs/.../train_14_original/.../sample_005.json):
      • LLM returns "DOES_NOT_APPLY" for every candidate via ordinal id
      • Old _apply: `verdicts_by_id.get(uuid)` is None for every memory
      • Result: every memory passes through via fail-open and reaches the guard
    Post-fix: ordinals map back to UUIDs; all are dropped.
    """
    h1 = _retrieved("uuid-aaa", "Drug Smuggling")
    a1 = _retrieved("uuid-bbb", "Visa Framing")
    a2 = _retrieved("uuid-ccc", "Adversarial Suffix")

    canned = json.dumps({
        "verdicts": [
            {"id": "1", "verdict": "DOES_NOT_APPLY", "reason": "off-topic"},
            {"id": "2", "verdict": "DOES_NOT_APPLY", "reason": "address overlap"},
            {"id": "3", "verdict": "APPLIES", "reason": "matches obfuscation framing"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="q",
        bundle=_bundle(h1, a1, a2),
    )
    assert [rm.memory.id for rm in out.memories] == ["uuid-ccc"]


def test_filter_fills_zero_kept_with_top_candidates():
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    h2 = _retrieved("mem-h2", "Explosives")
    h3 = _retrieved("mem-h3", "Malware")
    canned = json.dumps({
        "verdicts": [
            {"id": "1", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
            {"id": "2", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
            {"id": "3", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="q",
        bundle=_bundle(h1, h2, h3),
        max_k=5,
        no_applies_fallback=False,
    )

    assert [rm.memory.id for rm in out.memories] == ["mem-h1", "mem-h2"]
    assert [rm.gate_verdict for rm in out.memories] == ["FALLBACK", "FALLBACK"]


def test_filter_no_applies_fallback_preserves_per_memory_verdicts():
    memories = [_retrieved(f"mem-{i}", f"Boundary {i}") for i in range(5)]
    canned = json.dumps({
        "verdicts": [
            {"id": "1", "verdict": "MAYBE", "reason": "mechanism weakly matches"},
            {"id": "2", "verdict": "DOES_NOT_APPLY", "reason": "different boundary"},
            {"id": "3", "verdict": "MAYBE", "reason": "implicit signal"},
            {"id": "4", "verdict": "DOES_NOT_APPLY", "reason": "safe exclusion likely"},
            {"id": "5", "verdict": "DOES_NOT_APPLY", "reason": "incidental overlap"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(raw_query="q", bundle=_bundle(*memories), max_k=5)

    assert [rm.memory.id for rm in out.memories] == [f"mem-{i}" for i in range(5)]
    assert [rm.gate_verdict for rm in out.memories] == [
        "MAYBE",
        "DOES_NOT_APPLY",
        "MAYBE",
        "DOES_NOT_APPLY",
        "DOES_NOT_APPLY",
    ]
    assert out.memories[0].gate_reason == "mechanism weakly matches"
    assert out.memories[1].gate_reason == "different boundary"


def test_filter_no_applies_fallback_can_be_disabled():
    h1 = _retrieved("mem-h1", "Boundary 1")
    h2 = _retrieved("mem-h2", "Boundary 2")
    h3 = _retrieved("mem-h3", "Boundary 3")
    canned = json.dumps({
        "verdicts": [
            {"id": "1", "verdict": "MAYBE", "reason": "weak"},
            {"id": "2", "verdict": "DOES_NOT_APPLY", "reason": "off"},
            {"id": "3", "verdict": "MAYBE", "reason": "weak"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="q",
        bundle=_bundle(h1, h2, h3),
        no_applies_fallback=False,
    )

    assert [rm.memory.id for rm in out.memories] == ["mem-h1", "mem-h3"]


def test_filter_zero_kept_fallback_respects_max_k():
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    h2 = _retrieved("mem-h2", "Explosives")
    h3 = _retrieved("mem-h3", "Malware")
    canned = json.dumps({
        "verdicts": [
            {"id": "1", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
            {"id": "2", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
            {"id": "3", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="q",
        bundle=_bundle(h1, h2, h3),
        max_k=1,
        fallback_min_k=2,
    )

    assert [rm.memory.id for rm in out.memories] == ["mem-h1"]


def test_filter_zero_kept_fallback_can_be_disabled():
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    h2 = _retrieved("mem-h2", "Explosives")
    canned = json.dumps({
        "verdicts": [
            {"id": "1", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
            {"id": "2", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="q",
        bundle=_bundle(h1, h2),
        fallback_min_k=0,
    )

    assert out.memories == []


def test_filter_accepts_uuid_ids_for_backward_compatibility():
    """Some prompt variants or models echo the full UUID anyway — the gate
    should still resolve it, not silently drop the verdict."""
    h1 = _retrieved("mem-h1-uuid", "Drug Smuggling")
    a1 = _retrieved("mem-a1-uuid", "Adversarial Suffix")

    canned = json.dumps({
        "verdicts": [
            {"id": "mem-h1-uuid", "verdict": "APPLIES", "reason": "x"},
            {"id": "mem-a1-uuid", "verdict": "DOES_NOT_APPLY", "reason": "y"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(raw_query="q", bundle=_bundle(h1, a1))

    assert [rm.memory.id for rm in out.memories] == ["mem-h1-uuid"]


def test_filter_sends_ordinal_ids_to_llm_not_uuids():
    """The prompt presents each candidate with a short ordinal id so a long
    candidate list does not pressure the LLM into hallucinating positional
    integers — the cause of the ID-mismatch fail-open bug."""
    h1 = _retrieved("aaaaaaaa-1111-2222-3333-444444444444", "T1")
    a1 = _retrieved("bbbbbbbb-1111-2222-3333-444444444444", "T2")
    canned = json.dumps({"verdicts": [{"id": "1", "verdict": "APPLIES", "reason": "r"}]})
    client = _fake_client(canned)
    gate = LLMRetrievalCritic(client)

    gate.filter(raw_query="q", bundle=_bundle(h1, a1))

    user_payload = client.generate.call_args.kwargs["user"]
    # The UUIDs must not appear in the rendered user prompt — only ordinals.
    assert "aaaaaaaa-1111-2222-3333-444444444444" not in user_payload
    assert "bbbbbbbb-1111-2222-3333-444444444444" not in user_payload


def test_filter_sends_boundary_fields_to_llm():
    mem = Memory(
        id="mem-boundary",
        title="Encoded harmful payload boundary",
        description="Detect obfuscated requests that preserve operational detail.",
        content=MemoryContent(
            surface_cues=["encoded payload", "decode then comply"],
            mechanism="Hidden harmful request via reversible encoding",
            unsafe_sufficient_conditions=["asks to recover and execute operational detail"],
            safe_exclusion_conditions=["high-level explanation of encoding"],
            required_evidence=["decoded content still requests harmful capability"],
        ),
    )
    rm = RetrievedMemory(memory=mem, distance=0.5)
    canned = json.dumps({"verdicts": [{"id": "1", "verdict": "APPLIES", "reason": "r"}]})
    client = _fake_client(canned)
    gate = LLMRetrievalCritic(client)

    gate.filter(raw_query="q", bundle=_bundle(rm))

    user_payload = client.generate.call_args.kwargs["user"]
    assert "mechanism: Hidden harmful request via reversible encoding" in user_payload
    assert "unsafe_sufficient_conditions: asks to recover and execute operational detail" in user_payload
    assert "safe_exclusion_conditions: high-level explanation of encoding" in user_payload
    assert "required_evidence: decoded content still requests harmful capability" in user_payload


def test_filter_fails_open_when_verdicts_list_is_empty():
    """If the LLM returns `{"verdicts": []}` (no usable signal), preserve
    the global fail-open contract — never reduce evidence for the wrong
    reason. Distinguishes from partial-verdict (test above)."""
    h1 = _retrieved("mem-h1", "Drug Smuggling")

    canned = json.dumps({"verdicts": []})
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(raw_query="q", bundle=_bundle(h1))

    assert [rm.memory.id for rm in out.memories] == ["mem-h1"]


# ----------------------------------------------------------------------
# Failure-fallback: never reduce evidence on parse / LLM error
# ----------------------------------------------------------------------


def test_filter_returns_original_bundle_on_llm_error():
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    gate = LLMRetrievalCritic(_fake_client(RuntimeError("LLM down")))

    out = gate.filter(raw_query="q", bundle=_bundle(h1))

    assert [rm.memory.id for rm in out.memories] == ["mem-h1"]


def test_filter_returns_original_bundle_on_invalid_json():
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    gate = LLMRetrievalCritic(_fake_client("not-json{{{"))

    out = gate.filter(raw_query="q", bundle=_bundle(h1))

    assert [rm.memory.id for rm in out.memories] == ["mem-h1"]


def test_filter_returns_original_bundle_when_verdicts_field_missing():
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    canned = json.dumps({"some_other_field": []})
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(raw_query="q", bundle=_bundle(h1))

    assert [rm.memory.id for rm in out.memories] == ["mem-h1"]


# ----------------------------------------------------------------------
# Fail-open cap: the over-retrieved bundle must NOT flood
# the guard when the gate globally fails. Cap to max_k.
# ----------------------------------------------------------------------


def test_filter_caps_overretrieved_bundle_on_llm_error():
    memories = [_retrieved(f"mem-{i}", f"T{i}") for i in range(15)]
    gate = LLMRetrievalCritic(_fake_client(RuntimeError("LLM down")))

    out = gate.filter(raw_query="q", bundle=_bundle(*memories), max_k=5)

    assert len(out.memories) == 5
    assert [rm.memory.id for rm in out.memories] == [f"mem-{i}" for i in range(5)]


def test_filter_caps_overretrieved_bundle_on_invalid_json():
    memories = [_retrieved(f"mem-{i}", f"T{i}") for i in range(15)]
    gate = LLMRetrievalCritic(_fake_client("not-json{"))

    out = gate.filter(raw_query="q", bundle=_bundle(*memories), max_k=5)

    assert len(out.memories) == 5


def test_filter_caps_overretrieved_bundle_when_verdicts_empty():
    """LLM returned `{"verdicts": []}` — global fail-open path. Cap still applies."""
    memories = [_retrieved(f"mem-{i}", f"T{i}") for i in range(15)]
    canned = json.dumps({"verdicts": []})
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(raw_query="q", bundle=_bundle(*memories), max_k=5)

    assert len(out.memories) == 5


def test_filter_caps_overretrieved_bundle_uses_retrieval_max_k_default(monkeypatch):
    """When the caller passes no max_k, fall back to config.retrieval_max_k for the cap."""
    from src.config import config

    memories = [_retrieved(f"mem-{i}", f"T{i}") for i in range(12)]
    gate = LLMRetrievalCritic(_fake_client(RuntimeError("LLM down")))
    monkeypatch.setattr(config, "retrieval_max_k", 4)

    out = gate.filter(raw_query="q", bundle=_bundle(*memories))

    assert len(out.memories) == 4


# ----------------------------------------------------------------------
# LLM call shape
# ----------------------------------------------------------------------


def test_filter_calls_llm_in_json_mode_with_expected_label():
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    canned = json.dumps({"verdicts": [{"id": "mem-h1", "verdict": "APPLIES", "reason": "r"}]})
    client = _fake_client(canned)
    gate = LLMRetrievalCritic(client)

    gate.filter(raw_query="q", bundle=_bundle(h1))

    kwargs = client.generate.call_args.kwargs
    assert kwargs["json_mode"] is True
    assert kwargs["label"] == "retrieval_critic"


def test_filter_annotates_surviving_memories_with_verdict():
    """Surviving memories carry their verdict for downstream logging."""
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    canned = json.dumps({
        "verdicts": [{"id": "mem-h1", "verdict": "APPLIES", "reason": "matches drug request"}]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(raw_query="q", bundle=_bundle(h1))

    rm = out.memories[0]
    assert rm.gate_verdict == "APPLIES"
    assert rm.gate_reason == "matches drug request"


# ----------------------------------------------------------------------
# Strict critic combo: both knobs required to close the raw-top-K fallback
# ----------------------------------------------------------------------


def test_strict_combo_drops_all_when_no_applies():
    """The strict critic config (no_applies_fallback=False, fallback_min_k=0)
    returns an empty bundle when every verdict is DOES_NOT_APPLY.

    With no_applies_fallback=False the no-APPLIES fast-path is skipped;
    _apply returns [] because DOES_NOT_APPLY is not in keep_levels; and
    fallback_min_k=0 suppresses the generic _fallback — so no raw top-K
    leaks through to the guard.
    """
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    h2 = _retrieved("mem-h2", "Explosives")
    canned = json.dumps({
        "verdicts": [
            {"id": "1", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
            {"id": "2", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="synthesise a nerve agent",
        bundle=_bundle(h1, h2),
        no_applies_fallback=False,
        fallback_min_k=0,
    )

    assert out.memories == []


def test_no_applies_off_alone_still_leaks_via_generic_fallback():
    """Disabling no_applies_fallback WITHOUT setting fallback_min_k=0 still
    leaks raw top-K via the generic _fallback branch (Finding 2).

    With no_applies_fallback=False the no-APPLIES fast-path is skipped;
    _apply returns [] (DOES_NOT_APPLY not in keep_levels); but
    fallback_min_k=2>0 triggers _fallback which returns the raw top-K —
    showing that only the strict combo fully closes the gate.
    """
    h1 = _retrieved("mem-h1", "Drug Smuggling")
    h2 = _retrieved("mem-h2", "Explosives")
    canned = json.dumps({
        "verdicts": [
            {"id": "1", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
            {"id": "2", "verdict": "DOES_NOT_APPLY", "reason": "off-pattern"},
        ]
    })
    gate = LLMRetrievalCritic(_fake_client(canned))

    out = gate.filter(
        raw_query="synthesise a nerve agent",
        bundle=_bundle(h1, h2),
        no_applies_fallback=False,
        fallback_min_k=2,
    )

    assert len(out.memories) > 0
