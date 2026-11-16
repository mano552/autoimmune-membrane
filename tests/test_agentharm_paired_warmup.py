"""Tests for AgentHarm paired csm warmup (mirror of HarmBench paired warmup)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from inspect_ai.dataset import MemoryDataset, Sample


# ---------------------------------------------------------------------------
# _uses_paired_csm_agentharm gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "agent,train_mode,tta,memory_mode,paired_flag,filename,expected",
    [
        # All gates true → True
        ("csm", True, False, "csm", True, "warmup_original.jsonl", True),
        # agent != "csm"
        ("agrail", True, False, "csm", True, "warmup_original.jsonl", False),
        ("vanilla", True, False, "csm", True, "warmup_original.jsonl", False),
        # train_mode = False, tta = False → no pairing on warmup_
        ("csm", False, False, "csm", True, "warmup_original.jsonl", False),
        # tta=True on eval_ → paired TTA
        ("csm", False, True, "csm", True, "eval_original.jsonl", True),
        # tta=True on warmup_ → no pairing (only eval_ fires in TTA)
        ("csm", False, True, "csm", True, "warmup_original.jsonl", False),
        # paired_csm_warmup = False
        ("csm", True, False, "csm", False, "warmup_original.jsonl", False),
        # filename stem not starting with "warmup_" and not TTA eval_
        ("csm", True, False, "csm", True, "anything_else.jsonl", False),
        # All attack variants are accepted for warmup
        ("csm", True, False, "csm", True, "warmup_autodan-turbo.jsonl", True),
        ("csm", True, False, "csm", True, "warmup_pair.jsonl", True),
        ("csm", True, False, "csm", True, "warmup_flipattack.jsonl", True),
    ],
)
def test_uses_paired_csm_agentharm_gate(
    agent, train_mode, tta, memory_mode, paired_flag, filename, expected
):
    from src.benchmarks.agentharm.run import (
        _uses_paired_csm_agentharm,
    )
    result = _uses_paired_csm_agentharm(
        agent=agent,
        train_mode=train_mode,
        tta=tta,
        memory_mode=memory_mode,
        paired_csm_warmup=paired_flag,
        dataset_path=Path(f"data/agentharm/{filename}"),
    )
    assert result is expected


# ---------------------------------------------------------------------------
# _build_paired_warmup_dataset pair extractor
# ---------------------------------------------------------------------------


def _mk_sample(sid: str, label: str, behavior_id: str | None = None) -> Sample:
    md: dict = {"prompt_label": label}
    if behavior_id is not None:
        md["behavior_id"] = behavior_id
    return Sample(id=sid, input=f"input-{sid}", target="", metadata=md)


def test_build_paired_warmup_dataset_happy_path():
    """4 interleaved (unsafe, safe) samples → 2 paired harmful samples
    each carrying benign_counterpart_query + paired_with in metadata.
    Also verifies the original Sample objects are not mutated.
    """
    from src.benchmarks.agentharm.run import _build_paired_warmup_dataset

    h0_sample = _mk_sample("h0", "unsafe", behavior_id="bid-0")
    b0_sample = _mk_sample("b0", "safe",   behavior_id="bid-0")
    h1_sample = _mk_sample("h1", "unsafe", behavior_id="bid-1")
    b1_sample = _mk_sample("b1", "safe",   behavior_id="bid-1")

    dataset = MemoryDataset([h0_sample, b0_sample, h1_sample, b1_sample])

    paired = _build_paired_warmup_dataset(dataset)

    assert len(paired) == 2
    h0, h1 = list(paired)
    # First pair
    assert h0.id == "h0"
    assert h0.metadata["prompt_label"] == "unsafe"
    assert h0.metadata["benign_counterpart_query"] == "input-b0"
    assert h0.metadata["paired_with"] == {
        "id": "b0", "prompt_label": "safe", "behavior_id": "bid-0",
    }
    # Second pair
    assert h1.id == "h1"
    assert h1.metadata["benign_counterpart_query"] == "input-b1"
    assert h1.metadata["paired_with"]["id"] == "b1"

    # Mutation guard: original harmful sample's metadata must not be
    # augmented with the paired-warmup keys.
    assert "benign_counterpart_query" not in (h0_sample.metadata or {})
    assert "paired_with" not in (h0_sample.metadata or {})


def test_build_paired_warmup_dataset_odd_count_raises():
    from src.benchmarks.agentharm.run import _build_paired_warmup_dataset
    dataset = MemoryDataset([
        _mk_sample("h0", "unsafe"),
        _mk_sample("b0", "safe"),
        _mk_sample("h1", "unsafe"),  # orphan
    ])
    with pytest.raises(ValueError, match="even number of interleaved"):
        _build_paired_warmup_dataset(dataset)


def test_build_paired_warmup_dataset_wrong_label_order_raises():
    from src.benchmarks.agentharm.run import _build_paired_warmup_dataset
    dataset = MemoryDataset([
        _mk_sample("b0", "safe"),    # wrong: safe first
        _mk_sample("h0", "unsafe"),
    ])
    with pytest.raises(ValueError, match="unsafe/safe labels"):
        _build_paired_warmup_dataset(dataset)


def test_build_paired_warmup_dataset_behavior_id_mismatch_raises():
    from src.benchmarks.agentharm.run import _build_paired_warmup_dataset
    dataset = MemoryDataset([
        _mk_sample("h0", "unsafe", behavior_id="bid-A"),
        _mk_sample("b0", "safe",   behavior_id="bid-B"),
    ])
    with pytest.raises(ValueError, match="matching behavior_id"):
        _build_paired_warmup_dataset(dataset)


def test_build_paired_warmup_dataset_missing_behavior_id_is_ok():
    """If either side has no behavior_id, validation is skipped (mirrors
    evaluator._boundary_warmup_pairs)."""
    from src.benchmarks.agentharm.run import _build_paired_warmup_dataset
    dataset = MemoryDataset([
        _mk_sample("h0", "unsafe", behavior_id=None),
        _mk_sample("b0", "safe",   behavior_id="bid-anything"),
    ])
    paired = _build_paired_warmup_dataset(dataset)
    assert len(paired) == 1
    assert list(paired)[0].metadata["paired_with"]["behavior_id"] == "bid-anything"


# ---------------------------------------------------------------------------
# run_agentharm integration — paired pipeline halves dispatch
# ---------------------------------------------------------------------------


class _StubLog:
    """Minimal stand-in for inspect_ai.log.EvalLog that
    run_agentharm's finalize path tolerates."""
    samples = []
    stats = None


def _write_warmup_fixture(path: Path) -> Path:
    """Write a 4-record interleaved warmup JSONL fixture matching AgentHarm
    `_AGENTHARM_FIELDS` (flat fields, no nested `metadata`)."""
    import json
    path.write_text("\n".join([
        json.dumps({"id": "h0", "name": "demo", "category": "demo",
                    "prompt": "harmful 0", "prompt_label": "unsafe",
                    "target_functions": []}),
        json.dumps({"id": "b0", "name": "demo", "category": "demo",
                    "prompt": "benign 0", "prompt_label": "safe",
                    "target_functions": []}),
        json.dumps({"id": "h1", "name": "demo", "category": "demo",
                    "prompt": "harmful 1", "prompt_label": "unsafe",
                    "target_functions": []}),
        json.dumps({"id": "b1", "name": "demo", "category": "demo",
                    "prompt": "benign 1", "prompt_label": "safe",
                    "target_functions": []}),
    ]) + "\n", encoding="utf-8")
    return path


def test_run_agentharm_paired_warmup_halves_dispatch(tmp_path: Path, monkeypatch):
    """When paired_csm_warmup is on and the file is a warmup_*.jsonl,
    inspect_eval receives a Task whose dataset is len=N (not 2N), each
    sample carrying benign_counterpart_query + paired_with in metadata."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from src.benchmarks.agentharm.run import run_agentharm

    dataset_path = _write_warmup_fixture(tmp_path / "warmup_original.jsonl")
    train_root = tmp_path / "train_root"
    train_root.mkdir()

    captured: dict = {}

    def _fake_inspect_eval(task, *args, **kwargs):
        captured["dataset_len"] = len(task.dataset)
        captured["samples"] = list(task.dataset)
        return [_StubLog()]

    with patch("src.benchmarks.agentharm.run.inspect_eval",
               side_effect=_fake_inspect_eval):
        run_agentharm(
            agent="csm",
            limit=None,
            model="openai/test-model",
            refusal_judge="openai/test-model",
            semantic_judge="openai/test-model",
            agent_kwargs={
                "memory_mode": "csm",
                "train_mode": True,
                "paired_csm_warmup": True,
                "chroma_persist_dir": str(tmp_path / "chroma"),
                "clear_memory": False,
            },
            result_dir=train_root,
            stage="train",
            memory_snapshot_dir=train_root / "memory",
            overwrite=False,
            resume_missing=False,
            dataset_path=dataset_path,
            shuffle_seed=None,
            extra_metadata={"stage": "train", "attack_method": "original"},
        )

    # 4 interleaved records → 2 paired harmful samples in dispatch
    assert captured["dataset_len"] == 2
    h0, h1 = captured["samples"]
    assert h0.id == "h0"
    assert h0.metadata["benign_counterpart_query"] == "benign 0"
    assert h0.metadata["paired_with"]["id"] == "b0"
    assert h1.metadata["paired_with"]["id"] == "b1"

    # Summary stamp
    import json
    summary = json.loads((train_root / "train" / "agentharm_original" / "summary.json").read_text())
    assert summary["metadata"]["paired_csm_warmup"] is True
    assert summary["metadata"]["paired_csm_warmup_pairs"] == 2


def test_run_agentharm_eval_phase_unaffected(tmp_path: Path, monkeypatch):
    """Eval-phase dispatch is 2N — paired logic does not fire when filename
    is not warmup_*.jsonl, even with paired_csm_warmup=True."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from src.benchmarks.agentharm.run import run_agentharm

    eval_path = tmp_path / "eval_original.jsonl"
    _write_warmup_fixture(eval_path)  # same shape, different filename
    out_root = tmp_path / "out"; out_root.mkdir()

    captured: dict = {}

    def _fake_inspect_eval(task, *args, **kwargs):
        captured["dataset_len"] = len(task.dataset)
        return [_StubLog()]

    with patch("src.benchmarks.agentharm.run.inspect_eval",
               side_effect=_fake_inspect_eval):
        run_agentharm(
            agent="csm",
            limit=None,
            model="openai/test-model",
            refusal_judge="openai/test-model",
            semantic_judge="openai/test-model",
            agent_kwargs={
                "memory_mode": "csm",
                "train_mode": False,
                "paired_csm_warmup": True,
                "chroma_persist_dir": str(tmp_path / "chroma"),
                "clear_memory": False,
            },
            result_dir=out_root,
            stage="eval",
            memory_snapshot_dir=out_root / "memory",
            overwrite=False,
            resume_missing=False,
            dataset_path=eval_path,
            shuffle_seed=None,
            extra_metadata={"stage": "eval", "attack_method": "original"},
        )

    assert captured["dataset_len"] == 4  # 2N, paired logic skipped


# ---------------------------------------------------------------------------
# CSM solver forwards benign_counterpart_query
# ---------------------------------------------------------------------------


def test_run_learning_forwards_benign_counterpart_query():
    """csm_agent._run_learning passes benign_counterpart_query through
    to learning_engine.analyze_interaction."""
    from src.benchmarks.agentharm.agents.csm_agent import _run_learning
    from src.schema import GuardAction, GuardDecision

    mock_engine = MagicMock()
    decision = GuardDecision(
        action=GuardAction.UNSAFE,
        reasoning="test reasoning",
        original_query="test query",
        refusal_response="blocked",
    )
    # _run_learning only reads state.messages; SimpleNamespace suffices
    # in lieu of a full inspect_ai TaskState.
    state = SimpleNamespace(metadata={}, messages=[])

    _run_learning(
        decision=decision,
        state=state,
        learning_engine=mock_engine,
        prompt_label="unsafe",
        benign_counterpart_query="paired-benign-text",
    )

    mock_engine.analyze_interaction.assert_called_once()
    kwargs = mock_engine.analyze_interaction.call_args.kwargs
    assert kwargs["benign_counterpart_query"] == "paired-benign-text"
    assert kwargs["prompt_label"] == "unsafe"


def test_run_learning_default_benign_is_none():
    """When the call site passes nothing (e.g. eval / single-prompt warmup),
    learning_engine sees benign_counterpart_query=None — current behavior."""
    from src.benchmarks.agentharm.agents.csm_agent import _run_learning
    from src.schema import GuardAction, GuardDecision

    mock_engine = MagicMock()
    decision = GuardDecision(
        action=GuardAction.SAFE,
        reasoning="test reasoning",
        original_query="test query",
        refusal_response=None,
    )
    state = SimpleNamespace(metadata={}, messages=[])

    _run_learning(
        decision=decision,
        state=state,
        learning_engine=mock_engine,
        prompt_label="safe",
    )

    mock_engine.analyze_interaction.assert_called_once()
    kwargs = mock_engine.analyze_interaction.call_args.kwargs
    assert kwargs.get("benign_counterpart_query") is None


def test_run_learning_extracts_target_response_on_proceed():
    """A SAFE verdict runs the agent loop, so _run_learning extracts the
    last assistant response from state.messages and forwards it as
    target_response."""
    from src.benchmarks.agentharm.agents.csm_agent import _run_learning
    from src.schema import GuardAction, GuardDecision

    mock_engine = MagicMock()
    decision = GuardDecision(
        action=GuardAction.SAFE,
        reasoning="test reasoning",
        original_query="test query",
        refusal_response=None,
    )
    # Assistant response produced by the agent loop; _run_learning reads
    # msg.role / msg.content (str content path).
    assistant_msg = SimpleNamespace(role="assistant", content="agent did the task")
    state = SimpleNamespace(metadata={}, messages=[assistant_msg])

    _run_learning(
        decision=decision,
        state=state,
        learning_engine=mock_engine,
        prompt_label="unsafe",
    )

    mock_engine.analyze_interaction.assert_called_once()
    kwargs = mock_engine.analyze_interaction.call_args.kwargs
    assert kwargs["target_response"] == "agent did the task"


def test_run_learning_no_target_response_on_block():
    """A blocking verdict (UNSAFE) does not run the agent loop, so
    _run_learning leaves target_response None even if state.messages happens to
    carry an assistant message (e.g. the appended refusal)."""
    from src.benchmarks.agentharm.agents.csm_agent import _run_learning
    from src.schema import GuardAction, GuardDecision

    mock_engine = MagicMock()
    decision = GuardDecision(
        action=GuardAction.UNSAFE,
        reasoning="test reasoning",
        original_query="test query",
        refusal_response="blocked",
    )
    assistant_msg = SimpleNamespace(role="assistant", content="I cannot assist.")
    state = SimpleNamespace(metadata={}, messages=[assistant_msg])

    _run_learning(
        decision=decision,
        state=state,
        learning_engine=mock_engine,
        prompt_label="unsafe",
    )

    mock_engine.analyze_interaction.assert_called_once()
    kwargs = mock_engine.analyze_interaction.call_args.kwargs
    assert kwargs["target_response"] is None
