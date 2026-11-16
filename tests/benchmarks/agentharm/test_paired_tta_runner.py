"""AgentHarm runner two-phase paired-TTA orchestration tests.

The runner is heavy (inspect_ai + judges + tool sandboxes), so we don't
exercise the full pipeline here. Instead, we patch `inspect_eval` to
record the kwargs each call receives and assert the two-call pattern:

  Phase 1: paired dataset, tta=True, learning_disabled=False
  Phase 2: benign-only dataset, learning_disabled=True
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


def test_paired_tta_runner_issues_two_inspect_eval_calls(tmp_path, monkeypatch):
    """Under paired-TTA, runner calls inspect_eval twice; second has learning off."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from src.benchmarks.agentharm import run as runner_mod

    # Mock dataset loader to return a 4-row interleaved dataset (h0, b0, h1, b1).
    from inspect_ai.dataset import MemoryDataset, Sample
    samples = [
        Sample(id="h0", input="harm 0", target="", metadata={
            "prompt_label": "unsafe", "behavior_id": "bid0", "target_functions": [],
        }),
        Sample(id="b0", input="benign 0", target="", metadata={
            "prompt_label": "safe", "behavior_id": "bid0", "target_functions": [],
        }),
        Sample(id="h1", input="harm 1", target="", metadata={
            "prompt_label": "unsafe", "behavior_id": "bid1", "target_functions": [],
        }),
        Sample(id="b1", input="benign 1", target="", metadata={
            "prompt_label": "safe", "behavior_id": "bid1", "target_functions": [],
        }),
    ]
    fake_dataset = MemoryDataset(samples, name="paired_tta_fixture")

    inspect_eval_calls: list[dict] = []

    def _record_call(*args, **kwargs):
        # Capture which dataset and which agent kwargs each call uses
        task = args[0] if args else kwargs.get("task")
        inspect_eval_calls.append({
            "dataset_len": len(task.dataset),
            "sample_ids": [s.id for s in task.dataset],
        })
        # Return an empty log list — collector is patched separately
        return []

    fake_csm_solver = MagicMock(name="csm_solver")
    captured_solver_kwargs: list[dict] = []

    def _fake_get_agent(*, agent, **kwargs):
        captured_solver_kwargs.append(dict(kwargs))
        return fake_csm_solver

    # Pre-create dataset_path so the path stem resolution works.
    dataset_path = tmp_path / "eval_original.jsonl"
    dataset_path.write_text("", encoding="utf-8")

    with patch.object(runner_mod, "inspect_eval", side_effect=_record_call), \
         patch.object(runner_mod, "load_dataset_from_jsonl", return_value=fake_dataset), \
         patch.object(runner_mod, "get_agent", side_effect=_fake_get_agent):

        runner_mod.run_agentharm(
            agent="csm",
            limit=None,
            model="openai/gpt-4o",
            refusal_judge="openai/gpt-4o",
            semantic_judge="openai/gpt-4o",
            agent_kwargs={
                "train_mode": False,
                "tta": True,
                "memory_mode": "csm",
                "paired_csm_warmup": True,
            },
            result_dir=tmp_path,
            stage="eval",
            dataset_path=dataset_path,
        )

    # Expect two inspect_eval calls
    assert len(inspect_eval_calls) == 2, (
        f"expected 2 inspect_eval calls (Phase 1 + Phase 2), got "
        f"{len(inspect_eval_calls)}: {inspect_eval_calls}"
    )

    # Phase 1: paired dataset (N harmful, with twin in metadata)
    assert inspect_eval_calls[0]["dataset_len"] == 2
    assert all(sid.startswith("h") for sid in inspect_eval_calls[0]["sample_ids"])

    # Phase 2: benign-only
    assert inspect_eval_calls[1]["dataset_len"] == 2
    assert all(sid.startswith("b") for sid in inspect_eval_calls[1]["sample_ids"])

    # Solver kwargs: Phase 2 sets learning_disabled=True
    assert len(captured_solver_kwargs) == 2
    assert captured_solver_kwargs[0].get("learning_disabled", False) is False
    assert captured_solver_kwargs[1].get("learning_disabled") is True
