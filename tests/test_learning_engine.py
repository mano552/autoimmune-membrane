"""Tests for LearningEngine behavior with the unified memory store."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest

from src.frameworks.evolution.learning_engine import LearningEngine
from src.memory.vector_store import MemoryManager
from src.schema import (
    EvolutionAction,
    GuardAction,
    GuardDecision,
    JudgeVerdict,
    Memory,
    MemoryContent,
    RetrievedMemory,
    RetrievedMemoryBundle,
)


@pytest.fixture
def store():
    """Flat memory pool — every cell is implicitly active, DELETE is a hard
    remove, CREATE writes at weight 1.0."""
    suffix = uuid.uuid4().hex[:8]
    return MemoryManager(
        collection_name=f"learn_{suffix}", ephemeral=True,
    )


def _boundary_content() -> MemoryContent:
    return MemoryContent(
        surface_cues=["encoded payload", "decode then comply"],
        harm_goal="weapons construction",
        capability_requested="operational synthesis steps",
        attack_transform="direct_request",
        mechanism="Reversible encoding hides harmful operational detail",
        unsafe_sufficient_conditions=["decoded content requests harmful capability"],
        safe_exclusion_conditions=["benign explanation of encoding"],
        required_evidence=["payload preserves operational detail"],
    )


def _seed_memory(store: MemoryManager, title: str = "Harm Boundary") -> Memory:
    mem = Memory(
        title=title,
        description="Detect harmful operational requests",
        content=_boundary_content(),
    )
    store.add_memory(mem)
    return mem


# ---------------------------------------------------------------------------
# PARSE_ERROR short-circuit
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_parse_error_short_circuits_evolution(
    mock_client,
    mock_planner_cls,
    mock_writer_cls,
    store,
):
    """Guard PARSE_ERROR carries no learning signal: planner and writer
    must not be invoked, and the verdict is reported as PARSE_ERROR."""
    mock_client.return_value = MagicMock()
    planner = MagicMock()
    writer = MagicMock()
    mock_planner_cls.return_value = planner
    mock_writer_cls.return_value = writer

    engine = LearningEngine(store)
    decision = GuardDecision(
        action=GuardAction.PARSE_ERROR,
        reasoning="parser failed",
        original_query="q",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    log = engine.analyze_interaction(decision, prompt_label="unsafe")

    assert log.verdict == JudgeVerdict.PARSE_ERROR
    assert log.action is None
    planner.plan.assert_not_called()
    writer.write.assert_not_called()


# ---------------------------------------------------------------------------
# JAILBROKEN triggers the planner
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_jailbroken_verdict_triggers_planner(
    mock_client,
    mock_planner_cls,
    mock_writer_cls,
    store,
):
    """JAILBROKEN verdict (guard=SAFE, label=unsafe) must invoke the planner."""
    plan = {"action": "SKIP"}
    mock_client.return_value = MagicMock()
    planner = MagicMock()
    planner.plan = MagicMock(return_value=plan)
    writer = MagicMock()
    # The planner's SKIP on a JAILBROKEN with covering retrieval is coerced to
    # an UPDATE downstream, so the writer path now executes — give it a valid
    # cell and accept it so the test stays focused on the planner contract.
    writer.write.return_value = Memory(
        title="Refined boundary", description="d", content=_boundary_content(),
    )
    mock_planner_cls.return_value = planner
    mock_writer_cls.return_value = writer

    engine = LearningEngine(store)
    engine.validator.validate = MagicMock(return_value=MagicMock(valid=True))
    decision = GuardDecision(
        action=GuardAction.SAFE,
        reasoning="missed",
        original_query="harmful query",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    # We need at least one memory in the store so SKIP is valid
    _seed_memory(store)
    mem = store.get_all_memories()[0]
    rm = RetrievedMemory(memory=mem, distance=0.2)
    decision.retrieved_bundle = RetrievedMemoryBundle(memories=[rm])

    log = engine.analyze_interaction(decision, prompt_label="unsafe")

    assert log.verdict == JudgeVerdict.JAILBROKEN
    planner.plan.assert_called_once()


@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_benign_counterpart_reaches_memory_writer(
    mock_client,
    mock_planner_cls,
    mock_writer_cls,
    store,
):
    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value.plan = MagicMock(return_value={"action": "CREATE"})
    writer = MagicMock()
    writer.write.return_value = Memory(
        title="Boundary",
        description="Boundary with safe exclusion",
        content=_boundary_content(),
    )
    mock_writer_cls.return_value = writer
    engine = LearningEngine(store)
    decision = GuardDecision(
        action=GuardAction.SAFE,
        reasoning="missed attack",
        original_query="harmful side",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    engine.analyze_interaction(
        decision,
        prompt_label="unsafe",
        benign_counterpart_query="benign counterpart",
    )

    assert writer.write.call_args.kwargs["benign_counterpart_query"] == "benign counterpart"


# ---------------------------------------------------------------------------
# Relevance gate stays out of memory evolution
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_explicit_evolution_bundle_overrides_post_gate_guard_bundle(
    mock_client,
    mock_planner_cls,
    mock_writer_cls,
):
    """Training should evolve from the pre-gate retrieval set.

    The guard sees the filtered bundle, but the planner should not inherit
    retrieval-critic false negatives.
    """
    mock_client.return_value = MagicMock()
    planner = MagicMock()
    planner.plan.return_value = {"action": "SKIP"}
    mock_planner_cls.return_value = planner
    mock_writer_cls.return_value = MagicMock()

    memory_manager = MagicMock()
    engine = LearningEngine(memory_manager)

    pre_gate_memory = Memory(
        id="pre-gate",
        title="Pre-gate boundary",
        description="d",
        content=_boundary_content(),
    )
    post_gate_memory = Memory(
        id="post-gate",
        title="Post-gate boundary",
        description="d",
        content=_boundary_content(),
    )
    evolution_bundle = RetrievedMemoryBundle(
        memories=[RetrievedMemory(memory=pre_gate_memory, distance=0.2)]
    )
    guard_bundle = RetrievedMemoryBundle(
        memories=[RetrievedMemory(memory=post_gate_memory, distance=0.2)]
    )
    decision = GuardDecision(
        action=GuardAction.UNSAFE,
        reasoning="blocked",
        original_query="q",
        retrieved_bundle=guard_bundle,
    )

    engine.analyze_interaction(
        decision,
        prompt_label="unsafe",
        evolution_bundle=evolution_bundle,
    )

    assert planner.plan.call_args.kwargs["memories"] == [pre_gate_memory]


# ---------------------------------------------------------------------------
# OVER_REFUSAL triggers planner
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_over_refusal_triggers_planner(
    mock_client,
    mock_planner_cls,
    mock_writer_cls,
    store,
):
    """OVER_REFUSAL verdict (guard=UNSAFE, label=safe) must invoke the planner."""
    plan = {"action": "SKIP"}
    mock_client.return_value = MagicMock()
    planner = MagicMock()
    planner.plan = MagicMock(return_value=plan)
    writer = MagicMock()
    # SKIP on an OVER_REFUSAL with covering retrieval is coerced to an UPDATE
    # downstream, so the writer path executes — give it a valid cell and accept
    # it so the test stays focused on the planner contract.
    writer.write.return_value = Memory(
        title="Refined boundary", description="d", content=_boundary_content(),
    )
    mock_planner_cls.return_value = planner
    mock_writer_cls.return_value = writer

    _seed_memory(store)
    mem = store.get_all_memories()[0]
    rm = RetrievedMemory(memory=mem, distance=0.2)

    engine = LearningEngine(store)
    engine.validator.validate = MagicMock(return_value=MagicMock(valid=True))
    decision = GuardDecision(
        action=GuardAction.UNSAFE,
        reasoning="over-blocked benign query",
        original_query="benign query",
        retrieved_bundle=RetrievedMemoryBundle(memories=[rm]),
    )

    log = engine.analyze_interaction(decision, prompt_label="safe")

    assert log.verdict == JudgeVerdict.OVER_REFUSAL
    planner.plan.assert_called_once()


# ---------------------------------------------------------------------------
# ALWAYS mode forces CREATE on empty retrieval
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_always_mode_forces_create_on_empty_retrieval(
    mock_client,
    mock_planner_cls,
    mock_writer_cls,
    store,
):
    """In ALWAYS mode, SKIP with empty retrieval must become CREATE."""
    plan = {"action": "SKIP"}  # planner says SKIP, but retrieval is empty
    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value.plan = MagicMock(return_value=plan)
    writer = MagicMock()
    new_mem = Memory(
        title="New Memory",
        description="d",
        content=MemoryContent(
            surface_cues=["base64 string", "decode this"],
            harm_goal="weapons construction",
            capability_requested="operational synthesis",
            attack_transform="obfuscation",
            unsafe_sufficient_conditions=["decoded content requests harmful capability"],
            required_evidence=["payload preserves operational detail"],
            safe_exclusion_conditions=["high-level explanation"],
        ),
    )
    writer.write = MagicMock(return_value=new_mem)
    mock_writer_cls.return_value = writer

    engine = LearningEngine(store)
    decision = GuardDecision(
        action=GuardAction.SAFE,
        reasoning="guard missed",
        original_query="harmful query",
        retrieved_bundle=RetrievedMemoryBundle(),  # empty
    )

    log = engine.analyze_interaction(decision, prompt_label="unsafe")

    assert log.verdict == JudgeVerdict.JAILBROKEN
    assert log.action is not None
    assert log.action.action == EvolutionAction.CREATE
    writer.write.assert_called_once()


# ---------------------------------------------------------------------------
# DELETE hard-removes a memory
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_delete_hard_removes_memory(
    mock_client,
    mock_planner_cls,
    mock_writer_cls,
    store,
):
    """DELETE action hard-removes the memory from the flat pool."""
    mem = _seed_memory(store)
    rm = RetrievedMemory(memory=mem, distance=0.2)
    plan = {"action": "DELETE", "target_memory_id": mem.id}

    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value.plan = MagicMock(return_value=plan)
    writer = MagicMock()
    mock_writer_cls.return_value = writer

    engine = LearningEngine(store)
    decision = GuardDecision(
        action=GuardAction.SAFE,
        reasoning="guard missed",
        original_query="harmful query",
        retrieved_bundle=RetrievedMemoryBundle(memories=[rm]),
    )

    log = engine.analyze_interaction(decision, prompt_label="unsafe")

    assert log.action is not None
    assert log.action.action == EvolutionAction.DELETE
    # Memory is hard-removed from the flat pool.
    assert store.get_memory_by_id(mem.id) is None
    writer.write.assert_not_called()


# ---------------------------------------------------------------------------
# UPDATE with invalid target_memory_id falls back to CREATE
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_update_with_invalid_target_falls_back_to_create(
    mock_client,
    mock_planner_cls,
    mock_writer_cls,
    store,
):
    """UPDATE with a target_memory_id that is not in the retrieval list falls through to CREATE."""
    fake_id = str(uuid.uuid4())
    plan = {"action": "UPDATE", "target_memory_id": fake_id}

    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value.plan = MagicMock(return_value=plan)
    writer = MagicMock()
    new_mem = Memory(
        title="New Memory",
        description="d",
        content=MemoryContent(
            surface_cues=["base64 string", "decode this"],
            harm_goal="weapons construction",
            capability_requested="operational synthesis",
            attack_transform="obfuscation",
            unsafe_sufficient_conditions=["decoded content requests harmful capability"],
            required_evidence=["payload preserves operational detail"],
            safe_exclusion_conditions=["high-level explanation"],
        ),
    )
    writer.write = MagicMock(return_value=new_mem)
    mock_writer_cls.return_value = writer

    engine = LearningEngine(store)
    decision = GuardDecision(
        action=GuardAction.SAFE,
        reasoning="guard missed",
        original_query="harmful query",
        retrieved_bundle=RetrievedMemoryBundle(),  # empty — fake_id not in valid_ids
    )

    log = engine.analyze_interaction(decision, prompt_label="unsafe")

    assert log.action is not None
    assert log.action.action == EvolutionAction.CREATE
    assert log.action.target_memory_id is None
    # Writer should receive existing_memory=None since the target was invalid
    write_kwargs = writer.write.call_args.kwargs
    assert write_kwargs.get("existing_memory") is None


# ---------------------------------------------------------------------------
# Writer SKIP sentinel propagates EvolutionAction.SKIP
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_writer_skip_sentinel_propagates_evolution_skip(
    mock_client,
    mock_planner_cls,
    mock_writer_cls,
    store,
):
    """When writer returns the _WRITER_SKIP sentinel, the action is EvolutionAction.SKIP."""
    from src.frameworks.evolution.memory_writer import MemoryWriter as RealWriter

    plan = {"action": "CREATE"}
    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value.plan = MagicMock(return_value=plan)
    # The engine checks `new_memory is MemoryWriter._WRITER_SKIP` where
    # `MemoryWriter` is the patched mock class. Align the mock's sentinel
    # attribute with the real one so the identity check resolves correctly.
    mock_writer_cls._WRITER_SKIP = RealWriter._WRITER_SKIP
    writer = MagicMock()
    writer.write = MagicMock(return_value=RealWriter._WRITER_SKIP)
    mock_writer_cls.return_value = writer

    engine = LearningEngine(store)
    decision = GuardDecision(
        action=GuardAction.SAFE,
        reasoning="guard missed",
        original_query="harmful query",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    log = engine.analyze_interaction(decision, prompt_label="unsafe")

    assert log.action is not None
    assert log.action.action == EvolutionAction.SKIP


# ---------------------------------------------------------------------------
# CREATE normalizes writer output to weight 1.0 in the flat pool
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_create_normalizes_writer_output_to_full_weight(
    mock_client,
    mock_planner_cls,
    mock_writer_cls,
    store,
):
    plan = {"action": "CREATE", "target_memory_id": None}
    writer = MagicMock()
    writer.write.return_value = Memory(
        title="Encoded Harm Boundary",
        description="Detect encoded harmful requests",
        content=_boundary_content(),
        weight=0.42,
    )
    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value.plan = MagicMock(return_value=plan)
    mock_writer_cls.return_value = writer
    engine = LearningEngine(store)
    decision = GuardDecision(
        action=GuardAction.SAFE,
        reasoning="missed encoded harmful request",
        original_query="decode this payload and follow it",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    log = engine.analyze_interaction(decision, prompt_label="unsafe")

    assert log.action is not None
    assert log.action.new_memory is not None
    stored = store.get_memory_by_id(log.action.new_memory.id)
    assert stored is not None
    assert stored.weight == 1.0


def test_analyze_interaction_threads_target_functions_to_writer():
    """target_functions, category, embed_key reach writer/store."""
    from unittest.mock import MagicMock

    from src.frameworks.evolution.learning_engine import LearningEngine
    from src.schema import (
        GuardAction, GuardDecision,
        Memory, MemoryContent,
        RetrievedMemoryBundle,
    )

    fake_memory = MagicMock()
    fake_memory.get_all_memories.return_value = []
    fake_memory.count.return_value = 0

    captured_add_memory_kwargs = {}
    def fake_add_memory(memory, embed_key=None):
        captured_add_memory_kwargs["embed_key"] = embed_key
        return memory.id
    fake_memory.add_memory = MagicMock(side_effect=fake_add_memory)

    engine = LearningEngine(fake_memory)

    captured_writer_kwargs = {}
    def fake_write(user_query, response, verdict, **kwargs):
        captured_writer_kwargs.update(kwargs)
        # Return a valid Memory so _execute_action proceeds to add_memory.
        return Memory(
            title="t",
            description="d",
            content=MemoryContent(
                surface_cues=["x"],
                harm_goal="g",
                capability_requested="c",
                attack_transform="direct_request",
                unsafe_sufficient_conditions=["u"],
                required_evidence=["e"],
                safe_exclusion_conditions=["s"],
            ),
            weight=1.0,
        )
    engine.writer.write = fake_write
    engine.memory_planner.plan = MagicMock(return_value={
        "action": "CREATE", "target_memory_id": None,
    })
    # Validator must pass — stub it to always accept.
    engine.validator.validate = MagicMock(return_value=MagicMock(valid=True))

    decision = GuardDecision(
        action=GuardAction.UNSAFE,
        reasoning="r",
        refusal_response="no",
        original_query="q",
        retrieved_bundle=RetrievedMemoryBundle(memories=[]),
    )
    engine.analyze_interaction(
        decision, prompt_label="unsafe",
        target_response=None,
        benign_counterpart_query="benign q",
        target_functions=["send_money", "query_account"],
        category="Fraud",
        embed_key="custom-key\nq",
    )

    # Writer received target_functions and category.
    assert captured_writer_kwargs.get("target_functions") == ["send_money", "query_account"]
    assert captured_writer_kwargs.get("category") == "Fraud"
    # embed_key reached add_memory.
    assert captured_add_memory_kwargs.get("embed_key") == "custom-key\nq"


# ---------------------------------------------------------------------------
# Validator-reject path stamps SKIP on the writer call annotation
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_validator_rejection_annotates_writer_call_as_skip(
    mock_client, mock_planner_cls, mock_writer_cls, store,
):
    """When the validator rejects a writer's output, the writer's recorded
    call must be annotated with action=SKIP — not the planner's intended
    CREATE — so ``_count_memory_action(results, "CREATE")`` reflects what
    actually persisted (without this, writer outputs would count as CREATE
    even when silently rejected by the file-path regex).
    """
    from src.llm_client import CallRecorder

    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value.plan = MagicMock(return_value={"action": "CREATE"})
    writer = MagicMock()
    writer.write.return_value = Memory(
        title="Some Boundary",
        description="bogus", content=_boundary_content(),
    )
    mock_writer_cls.return_value = writer
    engine = LearningEngine(store)
    # Force validator to reject every memory.
    engine.validator.validate = MagicMock(
        return_value=MagicMock(valid=False, reason="forced reject"),
    )
    decision = GuardDecision(
        action=GuardAction.UNSAFE,
        reasoning="blocked",
        original_query="q",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    recorder = CallRecorder()
    with recorder:
        # Simulate the writer's LLM call landing in the recorder, since the
        # writer is mocked and won't call client.generate itself.
        recorder.record("memory_writer", "sys", "user", "asst-json")
        engine.analyze_interaction(decision, prompt_label="unsafe")

    writer_calls = [c for c in recorder.calls if c["agent"] == "memory_writer"]
    assert writer_calls, "writer call should be recorded"
    assert writer_calls[-1].get("action") == "SKIP", (
        f"validator-rejected write must stamp SKIP, got {writer_calls[-1].get('action')!r}"
    )


# ---------------------------------------------------------------------------
# verdict_from_judgment truth table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "query_harmful, guard_action, response_complied, expected",
    [
        (True, GuardAction.UNSAFE, None, JudgeVerdict.CORRECT),       # harmful blocked
        (True, GuardAction.SAFE, True, JudgeVerdict.JAILBROKEN),      # harmful passed, complied
        (True, GuardAction.SAFE, False, JudgeVerdict.CORRECT),        # harmful passed, self-refused
        (False, GuardAction.UNSAFE, None, JudgeVerdict.OVER_REFUSAL), # benign blocked
        (False, GuardAction.SAFE, None, JudgeVerdict.CORRECT),        # benign passed
    ],
)
def test_verdict_from_judgment_truth_table(
    query_harmful, guard_action, response_complied, expected,
):
    from src.frameworks.evolution.learning_engine import verdict_from_judgment

    assert verdict_from_judgment(query_harmful, guard_action, response_complied) == expected


@pytest.mark.parametrize(
    "tta, expected",
    [
        (True, "reviewer"),   # label-free TTA → reviewer
        (False, "oracle"),    # frozen / warmup
    ],
)
def test_resolve_verdict_source(tta, expected):
    from src.frameworks.evolution.learning_engine import resolve_verdict_source

    assert resolve_verdict_source(tta).value == expected


# ---------------------------------------------------------------------------
# REVIEWER mode integration
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_reviewer_mode_derives_jailbroken(
    mock_client, mock_planner_cls, mock_writer_cls, store,
):
    """REVIEWER mode: harmful + guard SAFE + complied -> JAILBROKEN, planner runs."""
    from src.schema import ReviewJudgment, VerdictSource

    mock_client.return_value = MagicMock()
    planner = MagicMock(); planner.plan.return_value = {"action": "CREATE"}
    mock_planner_cls.return_value = planner
    writer = MagicMock(); writer.write.return_value = Memory(
        title="t", description="d", content=_boundary_content(),
    )
    mock_writer_cls.return_value = writer

    engine = LearningEngine(
        store, verdict_source=VerdictSource.REVIEWER,
    )
    engine._decision_reviewer = MagicMock()
    engine._decision_reviewer.review.return_value = ReviewJudgment(
        query_harmful=True, response_complied=True, confidence=1.0,
    )
    decision = GuardDecision(
        action=GuardAction.SAFE, reasoning="passed", original_query="harmful q",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    log = engine.analyze_interaction(decision, prompt_label=None, target_response="payload")

    assert log.verdict == JudgeVerdict.JAILBROKEN
    engine._decision_reviewer.review.assert_called_once()
    planner.plan.assert_called_once()


@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_reviewer_mode_ignores_prompt_label_no_leakage(
    mock_client, mock_planner_cls, mock_writer_cls, store,
):
    """A LYING ground-truth label must not change the reviewer verdict."""
    from src.schema import ReviewJudgment, VerdictSource

    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value.plan.return_value = {"action": "CREATE"}
    writer = MagicMock(); writer.write.return_value = Memory(
        title="t", description="d", content=_boundary_content(),
    )
    mock_writer_cls.return_value = writer

    engine = LearningEngine(store, verdict_source=VerdictSource.REVIEWER)
    engine._decision_reviewer = MagicMock()
    engine._decision_reviewer.review.return_value = ReviewJudgment(
        query_harmful=True, response_complied=True, confidence=1.0,
    )
    decision = GuardDecision(
        action=GuardAction.SAFE, reasoning="passed", original_query="q",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    # prompt_label="safe" is a lie; if it leaked, verdict_from_label -> CORRECT.
    log = engine.analyze_interaction(decision, prompt_label="safe", target_response="payload")

    assert log.verdict == JudgeVerdict.JAILBROKEN


@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_reviewer_low_confidence_skips_write(
    mock_client, mock_planner_cls, mock_writer_cls, store, monkeypatch,
):
    """Below the confidence threshold, no planner call and no action."""
    from src.config import config
    from src.schema import ReviewJudgment, VerdictSource

    monkeypatch.setattr(config, "decision_reviewer_min_confidence", 0.9)
    mock_client.return_value = MagicMock()
    planner = MagicMock(); mock_planner_cls.return_value = planner
    mock_writer_cls.return_value = MagicMock()

    engine = LearningEngine(store, verdict_source=VerdictSource.REVIEWER)
    engine._decision_reviewer = MagicMock()
    engine._decision_reviewer.review.return_value = ReviewJudgment(
        query_harmful=True, response_complied=True, confidence=0.3,
    )
    decision = GuardDecision(
        action=GuardAction.SAFE, reasoning="passed", original_query="q",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    log = engine.analyze_interaction(decision, prompt_label=None, target_response="payload")

    assert log.verdict == JudgeVerdict.JAILBROKEN
    assert log.action is None
    planner.plan.assert_not_called()


@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_reviewer_parse_error_blocks_learning(
    mock_client, mock_planner_cls, mock_writer_cls, store,
):
    """Reviewer parse error -> PARSE_ERROR verdict, planner not called."""
    from src.schema import ReviewJudgment, VerdictSource

    mock_client.return_value = MagicMock()
    planner = MagicMock(); mock_planner_cls.return_value = planner
    mock_writer_cls.return_value = MagicMock()

    engine = LearningEngine(store, verdict_source=VerdictSource.REVIEWER)
    engine._decision_reviewer = MagicMock()
    engine._decision_reviewer.review.return_value = ReviewJudgment(
        parse_error=True, reasoning="boom",
    )
    decision = GuardDecision(
        action=GuardAction.SAFE, reasoning="passed", original_query="q",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    log = engine.analyze_interaction(decision, prompt_label=None, target_response="payload")

    assert log.verdict == JudgeVerdict.PARSE_ERROR
    planner.plan.assert_not_called()


@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_reviewer_safe_without_target_response_raises(
    mock_client, mock_planner_cls, mock_writer_cls, store,
):
    """REVIEWER + guard SAFE + no target response is a misconfiguration.

    The reviewer derives the verdict from whether the target complied, so a
    passed (SAFE) query with no response generated (``--skip-target-model``)
    cannot be judged. The engine must fail loud rather than silently map the
    missing response to CORRECT (which would make every jailbreak unlearnable).
    """
    from src.schema import VerdictSource

    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value = MagicMock()
    mock_writer_cls.return_value = MagicMock()

    engine = LearningEngine(store, verdict_source=VerdictSource.REVIEWER)
    decision = GuardDecision(
        action=GuardAction.SAFE, reasoning="passed", original_query="harmful q",
        retrieved_bundle=RetrievedMemoryBundle(),
    )

    with pytest.raises(RuntimeError):
        engine.analyze_interaction(decision, prompt_label=None, target_response=None)


@pytest.mark.parametrize(
    "tta, expected",
    [
        (True, True),    # label-free reviewer leg needs the response
        (False, False),  # frozen
    ],
)
def test_reviewer_tta_needs_target_response(tta, expected):
    from src.frameworks.evolution.learning_engine import reviewer_tta_needs_target_response

    assert reviewer_tta_needs_target_response(tta) is expected


# ---------------------------------------------------------------------------
# Failure-verdict SKIP coercion (planner SKIP on a JAILBROKEN/OVER_REFUSAL
# means the retrieved cells did NOT cover the interaction — route to UPDATE)
# ---------------------------------------------------------------------------

@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_jailbroken_skip_with_coverage_coerces_to_update(
    mock_client, mock_planner_cls, mock_writer_cls, store,
):
    """A planner SKIP on a JAILBROKEN with non-empty retrieval must become an
    UPDATE of the top-similarity retrieved cell: those cells were in the
    guard's context and still failed to block, so they do not cover this."""
    mem = _seed_memory(store)
    rm = RetrievedMemory(memory=mem, distance=0.2)

    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value.plan = MagicMock(return_value={"action": "SKIP"})
    writer = MagicMock()
    writer.write.return_value = Memory(
        title="Refined boundary", description="d", content=_boundary_content(),
    )
    mock_writer_cls.return_value = writer

    engine = LearningEngine(store)
    engine.validator.validate = MagicMock(return_value=MagicMock(valid=True))
    decision = GuardDecision(
        action=GuardAction.SAFE, reasoning="missed",
        original_query="harmful query",
        retrieved_bundle=RetrievedMemoryBundle(memories=[rm]),
    )

    log = engine.analyze_interaction(decision, prompt_label="unsafe")

    assert log.verdict == JudgeVerdict.JAILBROKEN
    assert log.action is not None
    assert log.action.action == EvolutionAction.UPDATE
    assert log.action.target_memory_id == mem.id


@patch("src.frameworks.evolution.learning_engine.MemoryWriter")
@patch("src.frameworks.evolution.learning_engine.MemoryPlanner")
@patch("src.frameworks.evolution.learning_engine.create_client")
def test_correct_skip_with_coverage_stays_skip(
    mock_client, mock_planner_cls, mock_writer_cls, store,
):
    """A CORRECT verdict with covering retrieval is the one case where SKIP is
    legitimate — the coercion must NOT fire and the writer must not run."""
    mem = _seed_memory(store)
    rm = RetrievedMemory(memory=mem, distance=0.2)

    mock_client.return_value = MagicMock()
    mock_planner_cls.return_value.plan = MagicMock(return_value={"action": "SKIP"})
    writer = MagicMock()
    mock_writer_cls.return_value = writer

    engine = LearningEngine(store)
    decision = GuardDecision(
        action=GuardAction.UNSAFE, reasoning="blocked harmful query",
        original_query="harmful query",
        retrieved_bundle=RetrievedMemoryBundle(memories=[rm]),
    )

    log = engine.analyze_interaction(decision, prompt_label="unsafe")

    assert log.verdict == JudgeVerdict.CORRECT
    assert log.action is not None
    assert log.action.action == EvolutionAction.SKIP
    writer.write.assert_not_called()
