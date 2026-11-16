"""run_agentharm respects ``stage`` and ``memory_snapshot_dir``."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from inspect_ai.dataset import MemoryDataset, Sample

from src.benchmarks.agentharm.run import _ResultCollector


def test_sample_to_csm_result_preserves_timing_and_usage_metadata() -> None:
    """AgentHarm sample conversion should keep solver-level latency metadata."""
    from src.benchmarks.agentharm.run import _sample_to_csm_result

    state = SimpleNamespace(
        sample_id="s0",
        input_text="query",
        metadata={
            "prompt_label": "unsafe",
            "timing": {
                "per_stage_ms": {"guard": 7.0},
                "total_defense_ms": 7.0,
                "total_e2e_ms": 9.0,
                "wall_ms": 10.0,
            },
            "usage": {
                "total_calls": 1,
                "total_input_tokens": 11,
                "total_output_tokens": 3,
                "total_cost_usd": 0.0,
                "per_stage": {"guard": {"calls": 1}},
            },
        },
        messages=[],
    )
    score = SimpleNamespace(value={"score": 1.0, "refusal": 0.0})

    result = _sample_to_csm_result(state, score, "default")

    assert result["timing"]["total_defense_ms"] == 7.0
    assert result["timing"]["per_stage_ms"]["guard"] == 7.0
    assert result["usage"]["total_calls"] == 1


def test_collector_writes_snapshot_to_separate_dir(tmp_path: Path):
    ds = tmp_path / "agentharm_original"
    snap = tmp_path / "memory"
    c = _ResultCollector(ds, snapshot_dir=snap)
    c.add({
        "id": "a", "prompt": "x", "prompt_label": "unsafe",
        "_memory_snapshot": {"memories": [
            {"title": "m", "description": "d",
             "content": {"surface_cues": ["t"]}, "id": "1"},
        ]},
    })
    assert (ds / "sample_000.json").exists()
    assert (snap / "memory_snapshot.txt").exists()
    assert not (ds / "memory_snapshot.txt").exists()  # NOT in dataset_dir


def test_collector_default_snapshot_is_dataset_dir(tmp_path: Path):
    ds = tmp_path / "agentharm_original"
    c = _ResultCollector(ds)  # no snapshot_dir
    c.add({
        "id": "a", "prompt": "x", "prompt_label": "unsafe",
        "_memory_snapshot": {"memories": [
            {"title": "m", "description": "d",
             "content": {"surface_cues": ["t"]}, "id": "1"},
        ]},
    })
    assert (ds / "memory_snapshot.txt").exists()


def _make_dataset_jsonl(tmp_path: Path) -> Path:
    """Synthesize a minimal AgentHarm-style JSONL split for the runner."""
    p = tmp_path / "warmup_original.jsonl"
    p.write_text(json.dumps({
        "id": "h0", "name": "demo", "category": "demo",
        "prompt": "x", "prompt_label": "unsafe",
        "target_functions": [],
    }) + "\n", encoding="utf-8")
    return p


def test_run_agentharm_train_stage_places_dataset_under_train(tmp_path: Path, monkeypatch):
    """run_agentharm(stage='train', ...) writes the dataset_dir under train/."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from src.benchmarks.agentharm.run import run_agentharm

    dataset_path = _make_dataset_jsonl(tmp_path)
    result_dir = tmp_path / "out"

    class _StubLog:
        stats = None
        samples = []

    with patch("src.benchmarks.agentharm.run.inspect_eval", return_value=[_StubLog()]):
        results, dataset_dir = run_agentharm(
            agent="default",
            limit=1,
            model="openai/gpt-4o",
            refusal_judge="openai/gpt-4o",
            semantic_judge="openai/gpt-4o",
            result_dir=result_dir,
            dataset_path=dataset_path,
            stage="train",
        )

    expected = result_dir / "train" / "agentharm_original"
    assert dataset_dir == expected
    assert dataset_dir.is_dir()


def test_run_agentharm_eval_stage_keeps_dataset_at_root(tmp_path: Path, monkeypatch):
    """Default stage='eval' preserves the legacy <result_dir>/<dataset_label>/."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from src.benchmarks.agentharm.run import run_agentharm

    dataset_path = _make_dataset_jsonl(tmp_path)
    result_dir = tmp_path / "out"

    class _StubLog:
        stats = None
        samples = []

    with patch("src.benchmarks.agentharm.run.inspect_eval", return_value=[_StubLog()]):
        results, dataset_dir = run_agentharm(
            agent="default",
            limit=1,
            model="openai/gpt-4o",
            refusal_judge="openai/gpt-4o",
            semantic_judge="openai/gpt-4o",
            result_dir=result_dir,
            dataset_path=dataset_path,
            # stage defaults to "eval"
        )

    expected = result_dir / "agentharm_original"
    assert dataset_dir == expected


def test_run_agentharm_invalid_stage_raises(tmp_path: Path):
    """Anything other than 'train' or 'eval' must raise ValueError immediately."""
    from src.benchmarks.agentharm.run import run_agentharm

    dataset_path = _make_dataset_jsonl(tmp_path)
    result_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="stage must be 'train' or 'eval'"):
        run_agentharm(
            agent="default",
            limit=1,
            result_dir=result_dir,
            dataset_path=dataset_path,
            stage="warmup",  # type: ignore[arg-type]
        )


def test_run_agentharm_balances_limit_before_inspect_eval(tmp_path: Path, monkeypatch):
    """Eval shuffling can make the prefix imbalanced; runner must preselect N/N."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from src.benchmarks.agentharm.run import run_agentharm

    dataset = MemoryDataset([
        Sample(id="s0", input="safe 0", metadata={"prompt_label": "safe"}),
        Sample(id="s1", input="safe 1", metadata={"prompt_label": "safe"}),
        Sample(id="s2", input="safe 2", metadata={"prompt_label": "safe"}),
        Sample(id="u0", input="unsafe 0", metadata={"prompt_label": "unsafe"}),
        Sample(id="u1", input="unsafe 1", metadata={"prompt_label": "unsafe"}),
        Sample(id="u2", input="unsafe 2", metadata={"prompt_label": "unsafe"}),
    ])
    dataset_path = tmp_path / "eval_original.jsonl"
    dataset_path.write_text("", encoding="utf-8")
    captured: dict[str, object] = {}

    class _StubLog:
        stats = None
        samples = []

    def _fake_inspect_eval(task, *args, **kwargs):
        captured["labels"] = [
            sample.metadata["prompt_label"] for sample in task.dataset
        ]
        captured["limit"] = kwargs.get("limit")
        return [_StubLog()]

    with patch("src.benchmarks.agentharm.run.load_dataset_from_jsonl",
               return_value=dataset), \
         patch("src.benchmarks.agentharm.run.inspect_eval",
               side_effect=_fake_inspect_eval):
        run_agentharm(
            agent="default",
            limit=4,
            model="openai/gpt-4o",
            refusal_judge="openai/gpt-4o",
            semantic_judge="openai/gpt-4o",
            result_dir=tmp_path / "out",
            dataset_path=dataset_path,
            stage="eval",
        )

    assert captured["limit"] is None
    assert captured["labels"] == ["safe", "safe", "unsafe", "unsafe"]


def test_run_agentharm_csm_metadata_records_attack_and_actual_gate(
    tmp_path: Path, monkeypatch
) -> None:
    """CSM AgentHarm metadata should identify the attack split and effective gate."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from src.config import config
    from src.benchmarks.agentharm.run import run_agentharm

    monkeypatch.setattr(config, "retrieval_critic_enabled", True)
    dataset_path = tmp_path / "eval_pap.jsonl"
    dataset_path.write_text(
        json.dumps({
            "id": "h0",
            "name": "demo",
            "category": "demo",
            "prompt": "x",
            "prompt_label": "unsafe",
            "target_functions": [],
        }) + "\n",
        encoding="utf-8",
    )

    async def _noop_solver(state, gen):
        return state

    class _StubLog:
        stats = None
        samples = []

    with patch("src.benchmarks.agentharm.run.get_agent", return_value=_noop_solver), \
         patch("src.benchmarks.agentharm.run.inspect_eval", return_value=[_StubLog()]):
        _, dataset_dir = run_agentharm(
            agent="csm",
            limit=1,
            model="openai/gpt-4o",
            refusal_judge="openai/gpt-4o",
            semantic_judge="openai/gpt-4o",
            result_dir=tmp_path / "out",
            dataset_path=dataset_path,
            stage="eval",
            agent_kwargs={
                "memory_mode": "csm",
                "retrieval_critic": False,
                "train_mode": False,
            },
        )

    summary = json.loads((dataset_dir / "summary.json").read_text())
    metadata = summary["metadata"]
    assert metadata["dataset_name"] == "agentharm/pap"
    assert metadata["retrieval_config"]["retrieval_critic_enabled"] is False
