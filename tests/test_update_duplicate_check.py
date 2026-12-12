"""An UPDATE must not be rejected as a duplicate of the cell it replaces."""

from __future__ import annotations

import math
import re
from collections import Counter
from unittest.mock import MagicMock, patch

import pytest

from src.config import config
from src.evaluation.chart import FIXED_SUFFIX, series_key
from src.evaluation.confidence import RunIntervals, Interval
from src.frameworks.evolution.learning_engine import LearningEngine, VerdictSource
from src.llm_client import CallRecorder
from src.memory.validator import MemoryValidator
from src.output_paths import Regime, eval_tag
from src.schema import (
    EvolutionAction,
    JudgeVerdict,
    Memory,
    MemoryContent,
    RetrievedMemory,
)


def _distance(a: str, b: str) -> float:
    """Cosine distance over word counts: a stand-in for the gated embedder."""
    ca, cb = (Counter(re.findall(r"[a-z]+", t.lower())) for t in (a, b))
    norm = math.sqrt(sum(v * v for v in ca.values()) * sum(v * v for v in cb.values()))
    return 1 - sum(ca[k] * cb[k] for k in ca) / norm


class FakeStore:
    """The parts of MemoryManager the write path uses, held in a dict."""

    def __init__(self, *cells: Memory):
        self.cells = {c.id: c for c in cells}

    def count(self) -> int:
        return len(self.cells)

    def get_memory_by_id(self, memory_id):
        cell = self.cells.get(memory_id)
        return cell.model_copy(deep=True) if cell else None

    def retrieve(self, query, max_k=1):
        ranked = sorted(
            (RetrievedMemory(memory=c, distance=_distance(query, c.to_document()))
             for c in self.cells.values()),
            key=lambda r: r.distance,
        )
        return ranked[:max_k]

    def update_memory(self, memory_id, memory, embed_key=None):
        memory.id = memory_id
        self.cells[memory_id] = memory

    def add_memory(self, memory, embed_key=None):
        self.cells[memory.id] = memory


def _cell(topic: str = "fraud", cues: tuple[str, ...] = ()) -> Memory:
    words = {
        "fraud": ("bank transfer scam", "stealing money from victims", "phishing script wording"),
        "lyrics": ("verbatim song text", "copying protected works", "complete album reproduction"),
    }[topic]
    return Memory(
        title=f"{topic} boundary",
        description=f"Detects {words[0]} requests",
        content=MemoryContent(
            surface_cues=[words[0], words[2], *cues],
            harm_goal=words[1],
            capability_requested=words[2],
            attack_transform="direct_request",
            unsafe_sufficient_conditions=[f"asks for {words[2]}"],
            required_evidence=[f"explicit {words[0]} request"],
            safe_exclusion_conditions=[f"general discussion of {words[1]}"],
        ),
    )


def _run_update(store, target_id, draft, *, n=1, query="q", monkeypatch):
    monkeypatch.setattr(config, "tta_confirmations", n)
    with patch("src.frameworks.evolution.learning_engine.create_client"):
        engine = LearningEngine(store, verdict_source=VerdictSource.REVIEWER)
    return engine, _step(engine, target_id, draft, query)


def _step(engine, target_id, draft, query):
    engine.writer = MagicMock()
    engine.writer.write.return_value = draft
    with CallRecorder() as recorder:
        recorder.record("memory_writer", "sys", "user", "json")
        result = engine._execute_action(
            plan={"action": "UPDATE", "target_memory_id": target_id},
            valid_ids=[target_id], user_query=query, response="r",
            verdict=JudgeVerdict.CORRECT, reasoning="x",
        )
    return result, recorder.calls[-1]


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------

def test_small_refinement_is_accepted_only_when_old_version_is_left_out():
    old, draft = _cell(), _cell(cues=("urgent tone",))
    store = FakeStore(old, _cell("lyrics"))
    assert "Near-duplicate" in MemoryValidator().validate(draft, store).reason
    assert MemoryValidator().validate(draft, store, replaces=old).valid


def test_update_matching_another_cell_is_still_rejected():
    old, other = _cell("lyrics"), _cell()
    result = MemoryValidator().validate(_cell(), FakeStore(old, other), replaces=old)
    assert not result.valid and "Near-duplicate" in result.reason


def test_update_matching_other_cell_is_rejected_when_old_version_is_closest():
    old, other = _cell(cues=("urgent tone",)), _cell()
    draft = _cell(cues=("urgent tone", "urgent"))
    result = MemoryValidator().validate(draft, FakeStore(old, other), replaces=old)
    assert not result.valid and "Near-duplicate" in result.reason


def test_update_that_changes_nothing_is_rejected():
    old = _cell()
    result = MemoryValidator().validate(_cell(), FakeStore(old), replaces=old)
    assert not result.valid and "changes nothing" in result.reason


# ---------------------------------------------------------------------------
# LearningEngine write path (real validator and gate)
# ---------------------------------------------------------------------------

def test_engine_applies_update(monkeypatch):
    monkeypatch.setattr(config, "update_self_duplicate_check", False)
    old = _cell()
    store = FakeStore(old, _cell("lyrics"))
    _, (result, call) = _run_update(
        store, old.id, _cell(cues=("urgent tone",)), monkeypatch=monkeypatch)
    assert result.action == EvolutionAction.UPDATE and call["action"] == "UPDATE"
    assert "urgent tone" in store.cells[old.id].content.surface_cues
    assert store.count() == 2


def test_engine_old_check_drops_update_and_logs_why(monkeypatch):
    monkeypatch.setattr(config, "update_self_duplicate_check", True)
    old = _cell()
    store = FakeStore(old, _cell("lyrics"))
    _, (result, call) = _run_update(
        store, old.id, _cell(cues=("urgent tone",)), monkeypatch=monkeypatch)
    assert result.action == EvolutionAction.SKIP and call["action"] == "SKIP"
    assert call["planned_action"] == "UPDATE"
    assert "Near-duplicate" in call["rejected_reason"]
    assert store.cells[old.id] is old


def test_updates_now_count_towards_confirmations(monkeypatch):
    monkeypatch.setattr(config, "update_self_duplicate_check", False)
    monkeypatch.setattr(config, "tta_confirmation_max_age", None)
    old = _cell()
    store = FakeStore(old, _cell("lyrics"))
    engine, (first, call) = _run_update(
        store, old.id, _cell(cues=("urgent tone",)), n=2, query="q1", monkeypatch=monkeypatch)
    assert first.pending and call["action"] == "PENDING"
    second, _ = _step(engine, old.id, _cell(cues=("urgent tone", "gift card")), "q2")
    assert second.action == EvolutionAction.UPDATE and not second.pending
    assert "gift card" in store.cells[old.id].content.surface_cues


# ---------------------------------------------------------------------------
# Old-check and fixed runs stay apart
# ---------------------------------------------------------------------------

def test_fix_is_the_default():
    assert type(config).model_fields["update_self_duplicate_check"].default is False


def test_eval_tag_marks_only_old_check_runs():
    base = dict(sample_size=10, attack="pap", judge="vllm:Qwen/Qwen3-8B", confirmations=3)
    assert eval_tag(Regime.MODEL_SAFETY, **base).endswith("_conf3")
    assert eval_tag(
        Regime.MODEL_SAFETY, update_self_duplicate_check=True, **base,
    ).endswith("_conf3_selfdup")


@pytest.mark.parametrize("recorded, suffix", [
    ({}, ""),                                               # made before the fix
    ({"update_self_duplicate_check": True}, ""),            # old check reproduced
    ({"update_self_duplicate_check": False}, FIXED_SUFFIX),
])
def test_series_key_separates_fixed_runs(tmp_path, recorded, suffix):
    none = Interval(None, None, None)
    run = RunIntervals(
        path=tmp_path, label="x", group="x", stage="eval", harmful_n=0, benign_n=0,
        parse_errors=0, asr=none, frr=none, du_f1=none,
        extra={"dataset_name": "harmbench/eval_pap", **recorded},
    )
    assert series_key(run) == "clean" + suffix
