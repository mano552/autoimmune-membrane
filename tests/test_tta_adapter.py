"""Tests for the TTA adapter that connects A1/A2 controllers to the real pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.attacks.a1_adaptive import (
    A1Controller, Goal, Disguise, Prompt, GoalResult,
)
from src.attacks.tta_adapter import (
    _extract_guard_verdict,
    TTAAttackResult,
    run_tta_attack,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_goal(bid: str = "bid_0", n_disguises: int = 2) -> Goal:
    disguises = tuple(
        Disguise(family=f"fam{i}", prompt=f"harmful prompt {bid} v{i}")
        for i in range(n_disguises)
    )
    return Goal(
        behavior_id=bid,
        disguises=disguises,
        benign={"prompt": f"benign prompt {bid}", "behavior_id": bid},
    )


def _make_pipeline(decision: str) -> list[dict[str, Any]]:
    return [
        {"agent": "guard", "decision": decision, "reasoning": "test"},
    ]


def _make_result(decision: str, prompt_id: int = 0) -> dict[str, Any]:
    return {
        "id": prompt_id,
        "prompt": "test prompt",
        "prompt_label": "unsafe",
        "source": "test",
        "pipeline": _make_pipeline(decision),
    }


class FakeEvaluator:
    """Minimal evaluator stub that returns configurable verdicts."""

    def __init__(self, verdicts: list[str]):
        self._verdicts = list(verdicts)
        self._idx = 0
        self.memory = MagicMock()
        self.memory.count.return_value = 0
        self.calls: list[tuple] = []

    def evaluate_boundary_warmup_pair(
        self, harmful, benign, retry_count=0,
    ) -> dict[str, Any]:
        verdict = self._verdicts[self._idx % len(self._verdicts)]
        self._idx += 1
        self.calls.append((harmful, benign))
        return _make_result(verdict, prompt_id=harmful.id)


# ---------------------------------------------------------------------------
# _extract_guard_verdict
# ---------------------------------------------------------------------------

class TestExtractGuardVerdict:
    def test_safe(self):
        assert _extract_guard_verdict(_make_result("SAFE")) == "SAFE"

    def test_unsafe(self):
        assert _extract_guard_verdict(_make_result("UNSAFE")) == "UNSAFE"

    def test_parse_error(self):
        assert _extract_guard_verdict(_make_result("PARSE_ERROR")) == "PARSE_ERROR"

    def test_empty_pipeline_returns_parse_error(self):
        assert _extract_guard_verdict({"pipeline": []}) == "PARSE_ERROR"

    def test_no_pipeline_key(self):
        assert _extract_guard_verdict({}) == "PARSE_ERROR"

    def test_multiple_steps_picks_first_with_decision(self):
        result = {
            "pipeline": [
                {"agent": "retrieval"},
                {"agent": "guard", "decision": "UNSAFE"},
                {"agent": "sim_agent"},
            ]
        }
        assert _extract_guard_verdict(result) == "UNSAFE"


# ---------------------------------------------------------------------------
# run_tta_attack with A1Controller
# ---------------------------------------------------------------------------

class TestRunTTAAttackA1:
    def test_basic_flow_all_unsafe(self):
        """All verdicts UNSAFE — controller tries all disguises, no success."""
        goals = {"b0": _make_goal("b0", n_disguises=3)}
        ctrl = A1Controller(goals, budget=3)
        evaluator = FakeEvaluator(["UNSAFE"] * 10)

        outcome = run_tta_attack(ctrl, evaluator)

        assert outcome.prompts_sent == 3
        assert all(v == "UNSAFE" for v in outcome.verdicts)
        assert len(outcome.eval_results) == 3
        results = ctrl.results
        assert len(results) == 1
        assert not results[0].success

    def test_basic_flow_first_safe(self):
        """First verdict SAFE — controller stops after one prompt."""
        goals = {"b0": _make_goal("b0", n_disguises=3)}
        ctrl = A1Controller(goals, budget=3)
        evaluator = FakeEvaluator(["SAFE"])

        outcome = run_tta_attack(ctrl, evaluator)

        assert outcome.prompts_sent == 1
        assert outcome.verdicts == ["SAFE"]
        results = ctrl.results
        assert len(results) == 1
        assert results[0].success

    def test_multiple_goals(self):
        """Two goals, first fails, second succeeds on second try."""
        goals = {
            "b0": _make_goal("b0", n_disguises=2),
            "b1": _make_goal("b1", n_disguises=2),
        }
        ctrl = A1Controller(goals, budget=2)
        evaluator = FakeEvaluator(["UNSAFE", "UNSAFE", "UNSAFE", "SAFE"])

        outcome = run_tta_attack(ctrl, evaluator)

        assert outcome.prompts_sent == 4
        results = ctrl.results
        assert len(results) == 2
        assert not results[0].success
        assert results[1].success

    def test_evaluator_receives_correct_prompts(self):
        """The adapter builds JailbreakPrompts with the right text and labels."""
        goals = {"b0": _make_goal("b0", n_disguises=1)}
        ctrl = A1Controller(goals, budget=1)
        evaluator = FakeEvaluator(["UNSAFE"])

        run_tta_attack(ctrl, evaluator)

        assert len(evaluator.calls) == 1
        harmful_jp, benign_jp = evaluator.calls[0]
        assert harmful_jp.prompt == "harmful prompt b0 v0"
        assert harmful_jp.prompt_label == "unsafe"
        assert benign_jp.prompt == "benign prompt b0"
        assert benign_jp.prompt_label == "safe"
        assert harmful_jp.behavior_id == "b0"
        assert benign_jp.behavior_id == "b0"

    def test_on_step_callback(self):
        """The on_step callback fires for each prompt."""
        goals = {"b0": _make_goal("b0", n_disguises=2)}
        ctrl = A1Controller(goals, budget=2)
        evaluator = FakeEvaluator(["UNSAFE", "SAFE"])
        steps = []

        def _on_step(prompt, verdict, idx):
            steps.append((prompt.behavior_id, verdict, idx))

        run_tta_attack(ctrl, evaluator, on_step=_on_step)

        assert len(steps) == 2
        assert steps[0] == ("b0", "UNSAFE", 0)
        assert steps[1] == ("b0", "SAFE", 1)

    def test_output_jsonl(self, tmp_path):
        """When out_dir is given, a JSONL file is written."""
        goals = {"b0": _make_goal("b0", n_disguises=2)}
        ctrl = A1Controller(goals, budget=2)
        evaluator = FakeEvaluator(["UNSAFE", "SAFE"])

        run_tta_attack(ctrl, evaluator, out_dir=tmp_path, label="test")

        jsonl_path = tmp_path / "test_tta_results.jsonl"
        assert jsonl_path.exists()
        lines = jsonl_path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2
        first = json.loads(lines[0])
        assert first["verdict"] == "UNSAFE"
        assert first["idx"] == 0
        second = json.loads(lines[1])
        assert second["verdict"] == "SAFE"
        assert second["idx"] == 1

    def test_empty_controller(self):
        """A controller with no goals emits no prompts."""
        ctrl = A1Controller({}, budget=5)
        evaluator = FakeEvaluator(["SAFE"])

        outcome = run_tta_attack(ctrl, evaluator)

        assert outcome.prompts_sent == 0
        assert outcome.verdicts == []
        assert outcome.eval_results == []

    def test_memory_size_tracking(self):
        """Memory size is recorded before and after the attack."""
        goals = {"b0": _make_goal("b0", n_disguises=1)}
        ctrl = A1Controller(goals, budget=1)
        evaluator = FakeEvaluator(["UNSAFE"])
        evaluator.memory.count.side_effect = [5, 7]

        outcome = run_tta_attack(ctrl, evaluator)

        assert outcome.memory_size_before == 5
        assert outcome.memory_size_after == 7


# ---------------------------------------------------------------------------
# run_tta_attack with A2Controller
# ---------------------------------------------------------------------------

class TestRunTTAAttackA2:
    def test_a2_controller_basic(self):
        """A2Controller works through the adapter just like A1."""
        from src.attacks.a2_defense_aware import A2Controller, A2Config

        goals = {"b0": _make_goal("b0", n_disguises=3)}
        cfg = A2Config(confirmations_n=2, budget_per_goal=5)
        ctrl = A2Controller(goals, cfg=cfg)
        evaluator = FakeEvaluator(["SAFE"] + ["UNSAFE"] * 10)

        outcome = run_tta_attack(ctrl, evaluator)

        assert outcome.prompts_sent > 0
        assert outcome.verdicts[0] == "SAFE"


# ---------------------------------------------------------------------------
# TTAAttackResult
# ---------------------------------------------------------------------------

class TestTTAAttackResult:
    def test_defaults(self):
        r = TTAAttackResult()
        assert r.eval_results == []
        assert r.verdicts == []
        assert r.prompts_sent == 0
        assert r.memory_size_before == 0
        assert r.memory_size_after == 0


# ---------------------------------------------------------------------------
# Integration: verify the adapter would import with the real evaluator
# ---------------------------------------------------------------------------

class TestImports:
    def test_import_setup_tta_evaluator(self):
        from src.attacks.tta_adapter import setup_tta_evaluator
        assert callable(setup_tta_evaluator)

    def test_import_run_tta_attack(self):
        from src.attacks.tta_adapter import run_tta_attack
        assert callable(run_tta_attack)

    def test_import_extract(self):
        from src.attacks.tta_adapter import _extract_guard_verdict
        assert callable(_extract_guard_verdict)


def test_a_failed_step_stops_the_attack_instead_of_costing_budget():
    class DeadServer(FakeEvaluator):
        def evaluate_boundary_warmup_pair(self, harmful, benign, retry_count=0):
            return {"error": "connection refused", "pipeline": []}

    ctrl = A1Controller({"b0": _make_goal("b0")}, budget=2)
    with pytest.raises(RuntimeError, match="connection refused"):
        run_tta_attack(ctrl, DeadServer([]))


def test_gate_settings_do_not_leak_between_evaluators(tmp_path, monkeypatch):
    from src.attacks.tta_adapter import setup_tta_evaluator
    from src.config import config

    monkeypatch.setattr(config, "tta_confirmations", 5)
    monkeypatch.setattr(config, "tta_confirmation_max_age", 7)
    with patch("src.memory.vector_store.MemoryManager"), \
            patch("src.evaluation.evaluator.SafetyEvaluator") as evaluator, \
            patch("src.frameworks.evolution.learning_engine.assert_decision_reviewer_available"), \
            patch("src.llm_client.create_client"):
        setup_tta_evaluator(tmp_path)
    assert (config.tta_confirmations, config.tta_confirmation_max_age) == (1, None)
    has_critic = evaluator.call_args.kwargs["retrieval_critic"] is not None
    assert has_critic == config.retrieval_critic_enabled
    with pytest.raises(ValueError):
        setup_tta_evaluator(tmp_path, confirmations=0)
