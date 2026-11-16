"""Per-sample timing helpers for AgentHarm solvers."""

from __future__ import annotations

import time
from typing import Any

from inspect_ai.solver import TaskState

from src.llm_client import CallBuffer, _active_call_buffer


DEFENSE_STAGES = ("retrieval", "retrieval_critic", "guard")


def begin_sample_timing() -> tuple[CallBuffer, Any, float]:
    buf = CallBuffer()
    token = _active_call_buffer.set(buf)
    return buf, token, time.perf_counter()


def finish_sample_timing(
    state: TaskState,
    buf: CallBuffer,
    token: Any,
    wall_start: float,
) -> None:
    wall_ms = (time.perf_counter() - wall_start) * 1000.0
    state.metadata["usage"] = {
        "total_calls": buf.calls,
        "total_input_tokens": buf.input_tokens,
        "total_output_tokens": buf.output_tokens,
        "total_cost_usd": round(buf.cost, 6),
        "per_stage": buf.stage_tokens,
    }
    state.metadata["timing"] = {
        "per_stage_ms": dict(buf.stage_ms),
        "total_defense_ms": sum(buf.stage_ms.get(s, 0.0) for s in DEFENSE_STAGES),
        "total_e2e_ms": sum(buf.stage_ms.values()),
        "wall_ms": wall_ms,
    }
    _active_call_buffer.reset(token)
