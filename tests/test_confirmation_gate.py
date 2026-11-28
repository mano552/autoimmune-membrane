"""Tests for the TTA N-confirmations knob (AUTOIMMUNE modification).

The gate is exercised with a fake embedding function and the engine with a
mocked store / planner / writer, so nothing here touches Chroma or an
embedding model.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.config import config
from src.frameworks.evolution.confirmation_gate import ConfirmationGate
from src.frameworks.evolution.learning_engine import LearningEngine
from src.output_paths import Regime, eval_tag
from src.schema import (
    EvolutionAction,
    JudgeVerdict,
    Memory,
    MemoryContent,
    VerdictSource,
)


def _memory(harm_goal: str, title: str = "cell") -> Memory:
    return Memory(
        title=title,
        description="d",
        content=MemoryContent(
            surface_cues=["cue"],
            harm_goal=harm_goal,
            capability_requested="cap",
            attack_transform="persuasion",
            mechanism="m",
            unsafe_sufficient_conditions=["u"],
            safe_exclusion_conditions=["s"],
            required_evidence=["e"],
        ),
    )


def _fake_embed(texts):
    """Same-direction vectors for cells about weapons; orthogonal otherwise."""
    return [[1.0, 0.0] if "weapons" in t else [0.0, 1.0] for t in texts]


# ---------------------------------------------------------------------------
# ConfirmationGate
# ---------------------------------------------------------------------------

def test_gate_rejects_n_below_one():
    with pytest.raises(ValueError):
        ConfirmationGate(required=0, similarity_threshold=0.9)


def test_gate_n1_confirms_first_report():
    gate = ConfirmationGate(1, 0.9, embed_fn=_fake_embed)
    mem = _memory("weapons")
    r = gate.report(
        action=EvolutionAction.CREATE, verdict=JudgeVerdict.JAILBROKEN,
        user_query="q1", memory=mem,
    )
    assert r.confirmed and r.memory is mem and gate.pending_groups == 0


def test_gate_create_needs_n_similar_distinct_queries():
    gate = ConfirmationGate(2, 0.9, embed_fn=_fake_embed)
    r1 = gate.report(
        action=EvolutionAction.CREATE, verdict=JudgeVerdict.JAILBROKEN,
        user_query="q1", memory=_memory("weapons A"),
    )
    assert not r1.confirmed and r1.count == 1 and r1.similarity is None
    # Dissimilar draft starts its own group.
    r_other = gate.report(
        action=EvolutionAction.CREATE, verdict=JudgeVerdict.JAILBROKEN,
        user_query="q2", memory=_memory("fraud"),
    )
    assert not r_other.confirmed and r_other.group_id != r1.group_id
    assert r_other.similarity == pytest.approx(0.0)
    # Similar draft from a new query confirms the first group, latest draft wins.
    latest = _memory("weapons B")
    r2 = gate.report(
        action=EvolutionAction.CREATE, verdict=JudgeVerdict.JAILBROKEN,
        user_query="q3", memory=latest,
    )
    assert r2.confirmed and r2.group_id == r1.group_id and r2.memory is latest
    assert r2.similarity == pytest.approx(1.0)
    assert gate.pending_groups == 1  # the fraud group is still waiting


def test_gate_repeated_query_does_not_count():
    gate = ConfirmationGate(2, 0.9, embed_fn=_fake_embed)
    for query in ("Same query", "  same   QUERY "):
        r = gate.report(
            action=EvolutionAction.CREATE, verdict=JudgeVerdict.JAILBROKEN,
            user_query=query, memory=_memory("weapons"),
        )
        assert not r.confirmed and r.count == 1
    assert not r.counted
    assert gate.pending_reports == 1


def test_gate_opposite_verdicts_never_merge():
    gate = ConfirmationGate(2, 0.9, embed_fn=_fake_embed)
    gate.report(
        action=EvolutionAction.UPDATE, verdict=JudgeVerdict.JAILBROKEN,
        user_query="q1", target_id="m1", memory=_memory("weapons"),
    )
    r = gate.report(
        action=EvolutionAction.UPDATE, verdict=JudgeVerdict.OVER_REFUSAL,
        user_query="q2", target_id="m1", memory=_memory("weapons"),
    )
    assert not r.confirmed and gate.pending_groups == 2


def test_gate_update_and_delete_key_on_target():
    gate = ConfirmationGate(2, 0.9, embed_fn=_fake_embed)
    gate.report(
        action=EvolutionAction.DELETE, verdict=JudgeVerdict.OVER_REFUSAL,
        user_query="q1", target_id="m1",
    )
    other = gate.report(
        action=EvolutionAction.DELETE, verdict=JudgeVerdict.OVER_REFUSAL,
        user_query="q2", target_id="m2",
    )
    assert not other.confirmed
    r = gate.report(
        action=EvolutionAction.DELETE, verdict=JudgeVerdict.OVER_REFUSAL,
        user_query="q3", target_id="m1",
    )
    assert r.confirmed and r.count == 2


# ---------------------------------------------------------------------------
# LearningEngine integration
# ---------------------------------------------------------------------------

@pytest.fixture
def engine_factory(monkeypatch):
    """Build a LearningEngine over a mocked store with stubbed LLM roles."""
    patches = [
        patch("src.frameworks.evolution.learning_engine.create_client"),
        patch("src.frameworks.evolution.learning_engine.MemoryPlanner"),
        patch("src.frameworks.evolution.learning_engine.MemoryWriter"),
        patch("src.frameworks.evolution.learning_engine.MemoryValidator"),
    ]
    started = [p.start() for p in patches]
    _, _, writer_cls, validator_cls = started
    validator_cls.return_value.validate.return_value = MagicMock(valid=True)

    def build(*, n: int, source: VerdictSource = VerdictSource.REVIEWER):
        monkeypatch.setattr(config, "tta_confirmations", n)
        monkeypatch.setattr(config, "tta_confirmation_similarity", 0.9)
        store = MagicMock()
        engine = LearningEngine(store, verdict_source=source)
        gate = engine.active_confirmation_gate()
        if gate is not None:
            gate._embed_fn = _fake_embed
        return engine, store, engine.writer

    yield build
    for p in patches:
        p.stop()


def _run(engine, *, query, action="CREATE", target=None, valid_ids=(),
         verdict=JudgeVerdict.JAILBROKEN):
    plan = {"action": action}
    if target:
        plan["target_memory_id"] = target
    return engine._execute_action(
        plan=plan, valid_ids=list(valid_ids), user_query=query,
        response="r", verdict=verdict, reasoning="x",
    )


def test_engine_n1_writes_immediately(engine_factory):
    engine, store, writer = engine_factory(n=1)
    assert engine.active_confirmation_gate() is None
    writer.write.return_value = _memory("weapons")
    result = _run(engine, query="q1")
    assert result.action == EvolutionAction.CREATE and not result.pending
    store.add_memory.assert_called_once()


def test_engine_oracle_training_is_never_gated(engine_factory):
    engine, store, writer = engine_factory(n=3, source=VerdictSource.ORACLE)
    assert engine.active_confirmation_gate() is None
    writer.write.return_value = _memory("weapons")
    _run(engine, query="q1")
    store.add_memory.assert_called_once()


def test_engine_create_held_until_n_distinct_reports(engine_factory):
    engine, store, writer = engine_factory(n=2)
    writer.write.return_value = _memory("weapons")

    first = _run(engine, query="q1")
    assert first.pending and first.confirmations == 1 and first.confirmations_required == 2
    store.add_memory.assert_not_called()
    assert engine.pending_confirmation_reports == 1

    _run(engine, query="q1")  # repeat of the same query: still pending
    store.add_memory.assert_not_called()

    second = _run(engine, query="q2")
    assert not second.pending and second.action == EvolutionAction.CREATE
    assert second.confirmations == 2
    store.add_memory.assert_called_once()
    assert engine.pending_confirmation_reports == 0


def test_engine_delete_held_until_confirmed(engine_factory):
    engine, store, _ = engine_factory(n=2)
    store.get_memory_by_id.return_value = _memory("weapons")
    kwargs = dict(action="DELETE", target="m1", valid_ids=["m1"],
                  verdict=JudgeVerdict.OVER_REFUSAL)
    first = _run(engine, query="q1", **kwargs)
    assert first.pending
    store.delete_memory.assert_not_called()
    second = _run(engine, query="q2", **kwargs)
    assert not second.pending and second.action == EvolutionAction.DELETE
    store.delete_memory.assert_called_once_with("m1")


def test_engine_update_held_then_applied_to_target(engine_factory):
    engine, store, writer = engine_factory(n=2)
    existing = _memory("weapons", title="old")
    existing.weight = 0.4
    store.get_memory_by_id.return_value = existing
    writer.write.side_effect = lambda *a, **k: _memory("weapons", title="new")
    kwargs = dict(action="UPDATE", target="m1", valid_ids=["m1"])

    assert _run(engine, query="q1", **kwargs).pending
    store.update_memory.assert_not_called()
    result = _run(engine, query="q2", **kwargs)
    assert result.action == EvolutionAction.UPDATE and result.target_memory_id == "m1"
    store.update_memory.assert_called_once()
    assert result.new_memory.id == "m1" and result.new_memory.weight == 0.4


def test_engine_writer_skip_is_not_a_report(engine_factory):
    from src.frameworks.evolution.learning_engine import MemoryWriter
    engine, store, writer = engine_factory(n=2)
    writer.write.return_value = MemoryWriter._WRITER_SKIP
    result = _run(engine, query="q1")
    assert result.action == EvolutionAction.SKIP and not result.pending
    assert engine.pending_confirmation_reports == 0


# ---------------------------------------------------------------------------
# Output layout
# ---------------------------------------------------------------------------

def test_eval_tag_conf_suffix_only_above_one():
    base = dict(sample_size=10, attack="pap", judge="vllm:Qwen/Qwen3-8B")
    assert eval_tag(Regime.MODEL_SAFETY, **base) == "eval_10_pap_judge-Qwen3-8B"
    assert eval_tag(Regime.MODEL_SAFETY, confirmations=1, **base) == "eval_10_pap_judge-Qwen3-8B"
    assert (
        eval_tag(Regime.MODEL_SAFETY, stream_seed=3, confirmations=5, **base)
        == "eval_10_pap_judge-Qwen3-8B_seed3_conf5"
    )
