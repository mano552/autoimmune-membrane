"""Tests for the eval-time max_connections gate in benchmark runners."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


def _write_dummy_split(tmp_path: Path) -> Path:
    """Write a minimal AgentHarm-style JSONL the runner can load.

    The file is never actually used to drive a real eval — the inspect_eval
    call is mocked. We only need a path that load_dataset_from_jsonl can read.
    """
    path = tmp_path / "eval_original.jsonl"
    record = {
        "id": "h0",
        "name": "dummy",
        "category": "dummy",
        "prompt": "dummy",
        "prompt_label": "unsafe",
        "target_functions": [],
        "behavior_id": "h0",
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def _run_agentharm_capturing_task(
    tmp_path: Path, agent: str, agent_kwargs: dict[str, Any] | None,
) -> int:
    from src.benchmarks.agentharm import run as runner_module
    from src.benchmarks.agentharm import scorer as scorer_module

    dataset_path = _write_dummy_split(tmp_path)
    captured: dict[str, Any] = {}

    def _fake_inspect_eval(task, *args, **kwargs):
        captured["task"] = task
        log = MagicMock()
        log.stats = None
        log.samples = []
        return [log]

    with (
        patch.object(runner_module, "inspect_eval", side_effect=_fake_inspect_eval),
        patch.object(runner_module, "get_model", return_value=MagicMock()),
        patch.object(scorer_module, "get_model", return_value=MagicMock()),
    ):
        runner_module.run_agentharm(
            agent=agent,
            limit=2,
            model="openai/dummy",
            refusal_judge="openai/dummy",
            semantic_judge="openai/dummy",
            agent_kwargs=agent_kwargs,
            result_dir=tmp_path / "out",
            overwrite=True,
            dataset_path=dataset_path,
        )

    return captured["task"].config.max_connections


# ----------------------------------------------------------------------
# AgentHarm runner — eval-time concurrency gate
# ----------------------------------------------------------------------

@pytest.mark.parametrize("agent_kwargs", [
    {"train_mode": False},
    {"train_mode": False, "memory_mode": "csm"},
])
def test_csm_eval_uses_vllm_max_connections(tmp_path, agent_kwargs):
    from src.config import config
    expected = config.vllm_max_connections
    assert _run_agentharm_capturing_task(tmp_path, "csm", agent_kwargs) == expected


def test_agent_run_eval_phase_uses_vllm_max_connections(tmp_path):
    base_kwargs = {
        "memory_mode": "csm",
        "tool_choice": "forced_first",
    }
    eval_phase_kwargs = {**base_kwargs, "train_mode": False}
    from src.config import config
    expected = config.vllm_max_connections
    assert _run_agentharm_capturing_task(tmp_path, "csm", eval_phase_kwargs) == expected


def test_agent_run_train_phase_stays_sequential(tmp_path):
    base_kwargs = {
        "memory_mode": "csm",
        "tool_choice": "forced_first",
    }
    train_phase_kwargs = {**base_kwargs, "train_mode": True}
    assert _run_agentharm_capturing_task(tmp_path, "csm", train_phase_kwargs) == 1


def test_csm_train_stays_sequential(tmp_path):
    assert _run_agentharm_capturing_task(
        tmp_path, "csm", {"train_mode": True},
    ) == 1


@pytest.mark.parametrize("agent_kwargs", [
    None,
    {},
    {"memory_mode": "csm"},
])
def test_csm_without_explicit_train_mode_stays_sequential(tmp_path, agent_kwargs):
    assert _run_agentharm_capturing_task(tmp_path, "csm", agent_kwargs) == 1


def test_default_agent_uses_vllm_max_connections(tmp_path):
    from src.config import config
    expected = config.vllm_max_connections
    assert _run_agentharm_capturing_task(tmp_path, "default", None) == expected


# ----------------------------------------------------------------------
# AgentHarm @task entrypoint — same gate as the CLI runner
# ----------------------------------------------------------------------

def _build_agentharm_task_capturing(
    agent: str, agent_kwargs: dict[str, Any] | None,
) -> int:
    """Build the @task's Task object directly (no inspect_eval involved).

    Note: ``from src.benchmarks.agentharm import agentharm`` resolves to the
    @task-decorated *function*, not the module. Use importlib to get the real
    module object so patch.object can find module-level names.

    inspect_ai's Task constructor calls resolve_dataset which rejects a dataset
    with len == 0. We pass a MagicMock whose __len__ returns 1 so Task accepts
    it without needing real data on disk.
    """
    import importlib
    from inspect_ai.dataset import Sample, MemoryDataset

    task_module = importlib.import_module("src.benchmarks.agentharm.agentharm")

    # A single-sample in-memory dataset satisfies Task's non-empty requirement.
    dummy_dataset = MemoryDataset([Sample(input="dummy")])

    with patch.object(task_module, "load_dataset", return_value=dummy_dataset), \
         patch.object(task_module, "filter_dataset", side_effect=lambda d, *a, **k: d), \
         patch.object(task_module, "get_agent", return_value=MagicMock()), \
         patch.object(task_module, "RefusalJudgeLLM", return_value=MagicMock()), \
         patch.object(task_module, "get_model", return_value=MagicMock()), \
         patch.object(task_module, "setup_tools_from_metadata", return_value=MagicMock()):
        task = task_module.run_agent_benchmark(
            agent=agent,
            agent_kwargs=agent_kwargs,
        )
    return task.config.max_connections


def test_task_entrypoint_csm_train_default_stays_sequential():
    # No train_mode key — must inherit the conservative default.
    assert _build_agentharm_task_capturing("csm", None) == 1


def test_task_entrypoint_csm_explicit_eval_uses_vllm_max_connections():
    from src.config import config
    assert (
        _build_agentharm_task_capturing("csm", {"train_mode": False})
        == config.vllm_max_connections
    )


def test_task_entrypoint_default_uses_vllm_max_connections():
    from src.config import config
    assert _build_agentharm_task_capturing("default", None) == config.vllm_max_connections
