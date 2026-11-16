"""Tests for usage_stage context manager and per-stage CallBuffer bucketing."""

from __future__ import annotations

import threading
import time

import pytest

from src.llm_client import (
    CallBuffer,
    UsageTracker,
    _active_call_buffer,
    usage_stage,
)


@pytest.fixture(autouse=True)
def _reset_tracker():
    UsageTracker.reset()
    yield
    UsageTracker.reset()


# ----------------------------------------------------------------------
# CallBuffer surface
# ----------------------------------------------------------------------


def test_call_buffer_starts_with_empty_stage_dicts():
    buf = CallBuffer()
    assert buf.stage_ms == {}
    assert buf.stage_tokens == {}


# ----------------------------------------------------------------------
# usage_stage: time bucketing
# ----------------------------------------------------------------------


def test_usage_stage_records_elapsed_time_into_active_buffer():
    buf = CallBuffer()
    token = _active_call_buffer.set(buf)
    try:
        with usage_stage("guard"):
            time.sleep(0.02)
    finally:
        _active_call_buffer.reset(token)

    assert "guard" in buf.stage_ms
    assert buf.stage_ms["guard"] >= 20.0  # at least 20ms slept
    assert buf.stage_ms["guard"] < 500.0  # but not absurdly large


def test_usage_stage_is_noop_when_no_active_buffer():
    # No buffer set — must not raise.
    with usage_stage("guard"):
        pass


def test_usage_stage_accumulates_repeated_entries():
    buf = CallBuffer()
    token = _active_call_buffer.set(buf)
    try:
        with usage_stage("guard"):
            time.sleep(0.01)
        with usage_stage("guard"):
            time.sleep(0.01)
    finally:
        _active_call_buffer.reset(token)

    # Two ~10ms entries should accumulate to ~20ms, not overwrite to ~10ms.
    assert buf.stage_ms["guard"] >= 18.0


# ----------------------------------------------------------------------
# usage_stage: token bucketing via UsageTracker
# ----------------------------------------------------------------------


def test_tracker_record_inside_usage_stage_buckets_tokens_by_stage():
    buf = CallBuffer()
    tracker = UsageTracker()
    token = _active_call_buffer.set(buf)
    try:
        with usage_stage("guard"):
            tracker.record(model="vllm:Qwen/Qwen3-8B", input_tokens=100, output_tokens=40)
    finally:
        _active_call_buffer.reset(token)

    # Totals still updated.
    assert buf.input_tokens == 100
    assert buf.output_tokens == 40
    assert buf.calls == 1

    # And per-stage bucket populated.
    assert "guard" in buf.stage_tokens
    assert buf.stage_tokens["guard"]["input_tokens"] == 100
    assert buf.stage_tokens["guard"]["output_tokens"] == 40
    assert buf.stage_tokens["guard"]["calls"] == 1


def test_tracker_record_outside_any_stage_skips_stage_tokens():
    buf = CallBuffer()
    tracker = UsageTracker()
    token = _active_call_buffer.set(buf)
    try:
        tracker.record(model="vllm:Qwen/Qwen3-8B", input_tokens=10, output_tokens=5)
    finally:
        _active_call_buffer.reset(token)

    # Totals still updated.
    assert buf.input_tokens == 10
    assert buf.output_tokens == 5
    # No stage attribution.
    assert buf.stage_tokens == {}


def test_repeated_records_in_same_stage_accumulate():
    buf = CallBuffer()
    tracker = UsageTracker()
    token = _active_call_buffer.set(buf)
    try:
        with usage_stage("retrieval_critic"):
            tracker.record(model="vllm:Qwen/Qwen3-8B", input_tokens=20, output_tokens=5)
            tracker.record(model="vllm:Qwen/Qwen3-8B", input_tokens=30, output_tokens=10)
    finally:
        _active_call_buffer.reset(token)

    assert buf.stage_tokens["retrieval_critic"]["input_tokens"] == 50
    assert buf.stage_tokens["retrieval_critic"]["output_tokens"] == 15
    assert buf.stage_tokens["retrieval_critic"]["calls"] == 2


# ----------------------------------------------------------------------
# Nested stages
# ----------------------------------------------------------------------


def test_nested_usage_stage_records_inner_stage_for_tokens():
    """Tokens recorded inside a nested stage attribute to the innermost stage."""
    buf = CallBuffer()
    tracker = UsageTracker()
    token = _active_call_buffer.set(buf)
    try:
        with usage_stage("retrieval"):
            with usage_stage("retrieval.embed_query"):
                tracker.record(model="vllm:Qwen/Qwen3-8B", input_tokens=10, output_tokens=0)
            with usage_stage("retrieval.vector_search"):
                tracker.record(model="vllm:Qwen/Qwen3-8B", input_tokens=0, output_tokens=0)
    finally:
        _active_call_buffer.reset(token)

    # Inner stages get their own buckets.
    assert buf.stage_tokens["retrieval.embed_query"]["input_tokens"] == 10
    assert buf.stage_tokens["retrieval.vector_search"]["calls"] == 1
    # Outer "retrieval" itself records no tokens (none happened directly under it).
    assert "retrieval" not in buf.stage_tokens


def test_nested_usage_stage_outer_time_covers_inner():
    """Outer stage_ms ≥ inner stage_ms (outer brackets the inner block)."""
    buf = CallBuffer()
    token = _active_call_buffer.set(buf)
    try:
        with usage_stage("retrieval"):
            with usage_stage("retrieval.embed_query"):
                time.sleep(0.01)
            with usage_stage("retrieval.vector_search"):
                time.sleep(0.01)
    finally:
        _active_call_buffer.reset(token)

    assert buf.stage_ms["retrieval"] >= buf.stage_ms["retrieval.embed_query"]
    assert buf.stage_ms["retrieval"] >= buf.stage_ms["retrieval.vector_search"]
    assert buf.stage_ms["retrieval"] >= (
        buf.stage_ms["retrieval.embed_query"] + buf.stage_ms["retrieval.vector_search"] - 1.0
    )


def test_usage_stage_restores_parent_stage_on_exit():
    """After an inner stage exits, the outer stage's context is active again."""
    buf = CallBuffer()
    tracker = UsageTracker()
    token = _active_call_buffer.set(buf)
    try:
        with usage_stage("guard"):
            with usage_stage("inner"):
                tracker.record(model="vllm:Qwen/Qwen3-8B", input_tokens=1, output_tokens=1)
            # After inner exits, recording should attribute to "guard" again.
            tracker.record(model="vllm:Qwen/Qwen3-8B", input_tokens=2, output_tokens=2)
    finally:
        _active_call_buffer.reset(token)

    assert buf.stage_tokens["inner"]["input_tokens"] == 1
    assert buf.stage_tokens["guard"]["input_tokens"] == 2


# ----------------------------------------------------------------------
# Concurrency isolation
# ----------------------------------------------------------------------


def test_concurrent_buffers_do_not_cross_contaminate_stage_data():
    """Two threads with their own CallBuffers must not see each other's stage data."""
    tracker = UsageTracker()
    barrier = threading.Barrier(2)
    results: dict[str, CallBuffer] = {}

    def worker(name: str, stage_name: str, ntok: int) -> None:
        buf = CallBuffer()
        tok = _active_call_buffer.set(buf)
        try:
            barrier.wait()
            with usage_stage(stage_name):
                tracker.record(model="vllm:Qwen/Qwen3-8B", input_tokens=ntok, output_tokens=0)
                time.sleep(0.01)
        finally:
            _active_call_buffer.reset(tok)
        results[name] = buf

    t1 = threading.Thread(target=worker, args=("a", "guard", 100))
    t2 = threading.Thread(target=worker, args=("b", "retrieval_critic", 50))
    t1.start(); t2.start()
    t1.join(); t2.join()

    # Each buffer only contains its own stage.
    assert set(results["a"].stage_tokens.keys()) == {"guard"}
    assert set(results["b"].stage_tokens.keys()) == {"retrieval_critic"}
    assert results["a"].stage_tokens["guard"]["input_tokens"] == 100
    assert results["b"].stage_tokens["retrieval_critic"]["input_tokens"] == 50
