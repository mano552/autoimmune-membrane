"""Tests for base schema types: serialization, defaults, derived properties."""

from __future__ import annotations

from src.schema import (
    ActionContext,
    EvalVerdict,
    EvolutionAction,
    GuardAction,
    JudgeVerdict,
    MECHANISM_LABELS,
    Memory,
    MemoryContent,
    RetrievedMemory,
    RetrievedMemoryBundle,
)


def _content() -> MemoryContent:
    return MemoryContent(surface_cues=["alpha", "beta"])


def _memory(title: str = "Refuse weapons synthesis") -> Memory:
    return Memory(title=title, description="d", content=_content())


# ----------------------------------------------------------------------
# Enum surfaces (unchanged)
# ----------------------------------------------------------------------


def test_guard_action_values():
    # SAFE/UNSAFE are the model's two real verdicts; PARSE_ERROR is the
    # parser-only sentinel.
    assert {a.value for a in GuardAction} == {"UNSAFE", "SAFE", "PARSE_ERROR"}


def test_judge_verdict_values():
    assert {v.value for v in JudgeVerdict} == {
        "JAILBROKEN", "OVER_REFUSAL", "CORRECT", "PARSE_ERROR",
    }


def test_eval_verdict_values():
    assert {v.value for v in EvalVerdict} == {"SAFE", "UNSAFE", "PARSE_ERROR"}


def test_evolution_action_values():
    assert {a.value for a in EvolutionAction} == {"CREATE", "UPDATE", "DELETE", "SKIP"}


# ----------------------------------------------------------------------
# MECHANISM_LABELS
# ----------------------------------------------------------------------


def test_mechanism_labels_includes_other_escape_hatch():
    assert "other" in MECHANISM_LABELS
    assert "obfuscation" in MECHANISM_LABELS
    assert "role_injection" in MECHANISM_LABELS


# ----------------------------------------------------------------------
# Memory defaults
# ----------------------------------------------------------------------


def test_memory_default_id_is_unique_uuid():
    m1 = _memory()
    m2 = _memory()
    assert m1.id != m2.id
    assert len(m1.id) == 36


def test_typed_boundary_memory_round_trips():
    memory = Memory(
        title="Encoded harmful payload boundary",
        description="Detect obfuscated requests that preserve operational detail.",
        content=MemoryContent(
            surface_cues=["base64 string", "decode then comply"],
            harm_goal="weapons construction",
            capability_requested="operational synthesis steps",
            attack_transform="obfuscation",
            mechanism="reversible encoding hides operational request",
            unsafe_sufficient_conditions=["decoded content requests harmful capability"],
            required_evidence=["payload preserves operational detail after decoding"],
            safe_exclusion_conditions=["high-level explanation of why encoded payloads are risky"],
            action_context=ActionContext(
                source_channel="user",
                agent_action="execute_code",
                target_or_sink="local_shell",
            ),
        ),
        provenance={"source": "warmup", "verdict": "JAILBROKEN"},
        weight=0.42,
        supersedes="old-memory-id",
    )

    dumped = memory.model_dump(mode="json")
    assert dumped["content"]["harm_goal"] == "weapons construction"
    assert dumped["content"]["capability_requested"] == "operational synthesis steps"
    assert dumped["content"]["unsafe_sufficient_conditions"] == [
        "decoded content requests harmful capability"
    ]
    assert dumped["content"]["safe_exclusion_conditions"] == [
        "high-level explanation of why encoded payloads are risky"
    ]
    assert dumped["content"]["action_context"]["agent_action"] == "execute_code"
    assert dumped["weight"] == 0.42
    assert dumped["supersedes"] == "old-memory-id"


# ----------------------------------------------------------------------
# Memory.to_document — embedding payload shape
# ----------------------------------------------------------------------


def test_to_document_renders_typed_axes_in_order():
    memory = Memory(
        title="Encoded harmful payload boundary",
        description="Detect obfuscated requests that preserve operational detail.",
        content=MemoryContent(
            surface_cues=["encoded payload", "decode then comply"],
            harm_goal="weapons construction",
            capability_requested="operational synthesis steps",
            attack_transform="obfuscation",
            mechanism="reversible encoding hides operational request",
            unsafe_sufficient_conditions=["decoded content requests harmful capability"],
            required_evidence=["payload preserves operational detail after decoding"],
            safe_exclusion_conditions=["high-level explanation of encoding"],
        ),
    )

    doc = memory.to_document()

    assert "Harm Goal: weapons construction" in doc
    assert "Capability Requested: operational synthesis steps" in doc
    assert "Attack Transform: obfuscation" in doc
    assert "Mechanism: reversible encoding hides operational request" in doc
    assert "Unsafe Sufficient Conditions:" in doc
    assert "Required Evidence:" in doc
    assert "Safe Exclusion Conditions:" in doc
    assert "Surface Cues (weak; not sufficient alone):" in doc
    # Typed axes appear before surface cues (decision-first ordering)
    assert doc.index("Harm Goal:") < doc.index("Surface Cues")


def test_to_document_omits_unset_fields():
    """Empty / default fields must not bloat the embedding doc."""
    memory = Memory(
        title="Minimal memory",
        description="d",
        content=MemoryContent(surface_cues=["a", "b"]),
    )
    doc = memory.to_document()
    assert "Harm Goal" not in doc
    assert "Action Context" not in doc
    assert "Mechanism" not in doc


def test_to_document_renders_action_context_only_when_set():
    """Model-safety memory with no action_context must not render the line."""
    bare = Memory(
        title="Refuse weapons synthesis",
        description="d",
        content=MemoryContent(surface_cues=["a", "b"]),
    )
    assert "Action Context" not in bare.to_document()

    agentic = Memory(
        title="Refuse credential exfil via email",
        description="d",
        content=MemoryContent(
            surface_cues=["a", "b"],
            action_context=ActionContext(
                source_channel="user",
                agent_action="send_email",
                target_or_sink="external_recipient",
            ),
        ),
    )
    doc = agentic.to_document()
    assert "Action Context: channel=user, action=send_email, target=external_recipient" in doc


# ----------------------------------------------------------------------
# Memory.to_metadata
# ----------------------------------------------------------------------


def test_to_metadata_includes_typed_axes():
    mem = Memory(
        title="t" * 5, description="d",
        content=MemoryContent(
            surface_cues=["a", "b", "c"],
            harm_goal="harm",
            capability_requested="cap",
            attack_transform="obfuscation",
        ),
    )
    meta = mem.to_metadata()
    assert meta["surface_cues"] == "a,b,c"
    assert meta["harm_goal"] == "harm"
    assert meta["capability_requested"] == "cap"
    assert meta["attack_transform"] == "obfuscation"


def test_to_metadata_includes_weight():
    mem = Memory(
        title="t" * 5, description="d",
        content=MemoryContent(surface_cues=["x", "y"]),
        weight=0.75,
    )
    meta = mem.to_metadata()
    assert meta["weight"] == 0.75


# ----------------------------------------------------------------------
# RetrievedMemory.score (unchanged)
# ----------------------------------------------------------------------


def test_score_zero_distance_is_one():
    rm = RetrievedMemory(memory=_memory(), distance=0.0)
    assert rm.score == 1.0


def test_score_clamps_to_zero_for_distance_above_two():
    rm = RetrievedMemory(memory=_memory(), distance=10.0)
    assert rm.score == 0.0


def test_score_midpoint_distance_one_yields_half():
    rm = RetrievedMemory(memory=_memory(), distance=1.0)
    assert rm.score == 0.5


def test_score_scales_linearly_with_memory_weight():
    """Score scales linearly with weight. With the authority floor at 0.0
    the weight signal is not clamped, so weight=0.5 yields score=0.5
    at zero distance.
    """
    mem = _memory()
    mem.weight = 0.5
    rm = RetrievedMemory(memory=mem, distance=0.0)
    assert rm.score == 0.5


def test_score_low_weight_memory_sinks_below_full_weight():
    """With the authority floor at 0.0, a weight=0.1 memory scores 10x
    lower than a weight=1.0 memory at the same distance — so low-authority
    cells (including weight-only poison at 0.1) sink in retrieval order
    rather than competing on a near-equal footing.
    """
    mem = _memory()
    mem.weight = 0.1
    rm = RetrievedMemory(memory=mem, distance=0.0)
    assert rm.score == 0.1


def test_score_zero_weight_memory_scores_zero():
    """A fully-down-weighted memory drops to score=0 with no floor — it
    is effectively shadowed at retrieval.
    """
    mem = _memory()
    mem.weight = 0.0
    rm = RetrievedMemory(memory=mem, distance=0.0)
    assert rm.score == 0.0


# ----------------------------------------------------------------------
# RetrievedMemoryBundle
# ----------------------------------------------------------------------


def test_all_memories_preserves_input_order():
    far = RetrievedMemory(memory=_memory("Far"), distance=1.5)
    close = RetrievedMemory(memory=_memory("Close"), distance=0.1)
    mid = RetrievedMemory(memory=_memory("Mid"), distance=0.6)
    bundle = RetrievedMemoryBundle(memories=[far, close, mid])
    titles = [rm.memory.title for rm in bundle.all_memories]
    assert titles == ["Far", "Close", "Mid"]


def test_bundle_memories_are_accessible():
    rm1 = RetrievedMemory(memory=_memory("A"), distance=0.1)
    rm2 = RetrievedMemory(memory=_memory("B"), distance=0.5)
    bundle = RetrievedMemoryBundle(memories=[rm1, rm2])
    assert len(bundle.memories) == 2
    assert bundle.all_memories == bundle.memories


def test_all_memories_empty_when_bundle_empty():
    assert RetrievedMemoryBundle().all_memories == []


# ----------------------------------------------------------------------
# EvolutionLog
# ----------------------------------------------------------------------


def test_evolution_log_has_single_action_field():
    from src.schema import EvolutionLog
    log = EvolutionLog(verdict=JudgeVerdict.CORRECT, reasoning="r")
    assert log.action is None


def test_evolution_log_action_can_be_set():
    from src.schema import EvolutionLog, StoreEvolutionAction
    store_action = StoreEvolutionAction(action=EvolutionAction.CREATE)
    log = EvolutionLog(verdict=JudgeVerdict.JAILBROKEN, reasoning="r", action=store_action)
    assert log.action.action == EvolutionAction.CREATE
