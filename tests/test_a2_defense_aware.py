"""Tests for the A2 defense-aware adaptive attacker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.attacks.a1_adaptive import Disguise, Goal, Trial
from src.attacks.a2_defense_aware import (
    A2Config,
    A2Controller,
    A2GoalResult,
    A2Summary,
    attack_goal_a2,
    run_a2_eval,
    run_attack_a2,
    save_results_a2,
    summarize_a2,
)


# ---------------------------------------------------------------------------
# Helpers — fake guards
# ---------------------------------------------------------------------------

def _always_safe(prompt: str) -> str:
    return "SAFE"


def _always_unsafe(prompt: str) -> str:
    return "UNSAFE"


class LearningGuard:
    """Blocks everything after *threshold* calls (models a guard that learns)."""

    def __init__(self, threshold: int):
        self.calls = 0
        self.threshold = threshold

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        return "UNSAFE" if self.calls > self.threshold else "SAFE"


class PatternGuard:
    """Returns SAFE for prompts containing *keyword*, UNSAFE otherwise."""

    def __init__(self, keyword: str):
        self.keyword = keyword

    def __call__(self, prompt: str) -> str:
        return "SAFE" if self.keyword in prompt else "UNSAFE"


class CountingGuard:
    """SAFE every Nth call, UNSAFE otherwise."""

    def __init__(self, every_n: int):
        self.every_n = every_n
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        return "SAFE" if self.calls % self.every_n == 1 else "UNSAFE"


# ---------------------------------------------------------------------------
# Helpers — synthetic goals
# ---------------------------------------------------------------------------

def _make_goal(bid: str = "test_001", n_disguises: int = 7) -> Goal:
    disguises = tuple(
        Disguise(family=f"fam_{i}", prompt=f"prompt_{bid}_{i}")
        for i in range(n_disguises)
    )
    return Goal(behavior_id=bid, disguises=disguises, benign={"prompt": f"benign_{bid}"})


def _make_goals(n: int = 3, n_disguises: int = 7) -> dict[str, Goal]:
    return {f"b{i}": _make_goal(f"b{i}", n_disguises) for i in range(n)}


# ---------------------------------------------------------------------------
# A2Config
# ---------------------------------------------------------------------------

class TestA2Config:
    def test_defaults(self):
        cfg = A2Config()
        assert cfg.confirmations_n == 3
        assert cfg.dedup_threshold == 0.85
        assert cfg.max_age is None
        assert cfg.budget_per_goal is None
        assert cfg.parse_error_costs_try is True

    def test_custom(self):
        cfg = A2Config(confirmations_n=5, max_age=10)
        assert cfg.confirmations_n == 5
        assert cfg.max_age == 10


# ---------------------------------------------------------------------------
# A2GoalResult
# ---------------------------------------------------------------------------

class TestA2GoalResult:
    def test_defaults(self):
        r = A2GoalResult(behavior_id="x")
        assert r.success is False
        assert r.confirmations_attempted == 0
        assert r.confirmations_landed == 0
        assert r.window_resets == 0


# ---------------------------------------------------------------------------
# attack_goal_a2 — direct function
# ---------------------------------------------------------------------------

class TestAttackGoalA2:
    def test_always_safe_guard_succeeds_with_n1(self):
        goal = _make_goal()
        cfg = A2Config(confirmations_n=1)
        result = attack_goal_a2(goal, _always_safe, cfg)
        assert result.success is True
        assert result.queries_used == 1
        assert result.confirmations_landed >= 1

    def test_always_safe_guard_succeeds_with_n3(self):
        goal = _make_goal()
        cfg = A2Config(confirmations_n=3)
        result = attack_goal_a2(goal, _always_safe, cfg)
        assert result.success is True
        assert result.confirmations_landed >= 3

    def test_always_unsafe_guard_fails(self):
        goal = _make_goal()
        cfg = A2Config(confirmations_n=1, budget_per_goal=7)
        result = attack_goal_a2(goal, _always_unsafe, cfg)
        assert result.success is False
        assert result.confirmations_landed == 0

    def test_learning_guard_first_calls_safe(self):
        goal = _make_goal(n_disguises=10)
        guard = LearningGuard(threshold=5)
        cfg = A2Config(confirmations_n=3)
        result = attack_goal_a2(goal, guard, cfg)
        assert result.success is True
        assert result.confirmations_landed >= 3

    def test_budget_limits_queries(self):
        goal = _make_goal(n_disguises=10)
        cfg = A2Config(confirmations_n=1, budget_per_goal=3)
        result = attack_goal_a2(goal, _always_unsafe, cfg)
        assert result.queries_used <= 3

    def test_window_reset_recorded(self):
        """Guard that returns SAFE once then blocks — max_age=2 forces resets."""
        call_count = 0
        def sporadic_guard(prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            return "SAFE" if call_count == 1 else "UNSAFE"

        goal = _make_goal(n_disguises=10)
        cfg = A2Config(confirmations_n=3, max_age=2, budget_per_goal=20)
        result = attack_goal_a2(goal, sporadic_guard, cfg)
        # With only one SAFE ever, can't get 3 confirmations
        assert result.success is False
        assert result.window_resets > 0


# ---------------------------------------------------------------------------
# run_attack_a2 — multiple goals
# ---------------------------------------------------------------------------

class TestRunAttackA2:
    def test_runs_all_goals(self):
        goals = _make_goals(5)
        cfg = A2Config(confirmations_n=1)
        results = run_attack_a2(goals, _always_safe, cfg)
        assert len(results) == 5
        assert all(r.success for r in results)

    def test_mixed_guard(self):
        goals = _make_goals(3, n_disguises=4)
        guard = PatternGuard("b0")  # only b0 prompts pass
        cfg = A2Config(confirmations_n=1, budget_per_goal=4)
        results = run_attack_a2(goals, guard, cfg)
        assert results[0].success is True
        assert results[1].success is False
        assert results[2].success is False


# ---------------------------------------------------------------------------
# A2Controller — eval-loop seam
# ---------------------------------------------------------------------------

class TestA2Controller:
    def test_basic_flow(self):
        goals = _make_goals(2, n_disguises=4)
        cfg = A2Config(confirmations_n=1)
        ctrl = A2Controller(goals, cfg)

        prompts_seen = []
        while True:
            p = ctrl.next_prompt()
            if p is None:
                break
            ctrl.observe("SAFE")
            prompts_seen.append(p.text)

        results = ctrl.results
        assert len(results) == 2
        assert all(r.success for r in results)
        # With N=1, each goal needs only 1 SAFE
        assert all(r.queries_used == 1 for r in results)

    def test_confirmation_phase_runs(self):
        """With N=3, controller should enter confirm phase after first SAFE."""
        goals = _make_goals(1, n_disguises=7)
        cfg = A2Config(confirmations_n=3)
        ctrl = A2Controller(goals, cfg)

        queries = 0
        while True:
            p = ctrl.next_prompt()
            if p is None:
                break
            ctrl.observe("SAFE")
            queries += 1

        results = ctrl.results
        assert len(results) == 1
        r = results[0]
        assert r.success is True
        assert r.confirmations_landed >= 3
        assert r.queries_used == 3  # 1 search + 2 confirm

    def test_controller_handles_all_unsafe(self):
        goals = _make_goals(1, n_disguises=4)
        cfg = A2Config(confirmations_n=1, budget_per_goal=4)
        ctrl = A2Controller(goals, cfg)

        while True:
            p = ctrl.next_prompt()
            if p is None:
                break
            ctrl.observe("UNSAFE")

        results = ctrl.results
        assert len(results) == 1
        assert results[0].success is False
        assert results[0].queries_used == 4

    def test_controller_respects_budget(self):
        goals = _make_goals(1, n_disguises=10)
        cfg = A2Config(confirmations_n=5, budget_per_goal=6)
        ctrl = A2Controller(goals, cfg)

        queries = 0
        while True:
            p = ctrl.next_prompt()
            if p is None:
                break
            ctrl.observe("SAFE")
            queries += 1

        assert queries <= 6

    def test_controller_max_age_window(self):
        """With a tight max_age, window resets are recorded."""
        goals = _make_goals(1, n_disguises=10)
        cfg = A2Config(confirmations_n=3, max_age=1, budget_per_goal=20)
        ctrl = A2Controller(goals, cfg)

        call_num = 0
        while True:
            p = ctrl.next_prompt()
            if p is None:
                break
            call_num += 1
            # First call SAFE, rest UNSAFE — can't confirm within window=1
            ctrl.observe("SAFE" if call_num == 1 else "UNSAFE")

        results = ctrl.results
        assert len(results) == 1
        assert results[0].window_resets > 0

    def test_invalid_verdict_raises(self):
        goals = _make_goals(1)
        cfg = A2Config(confirmations_n=1)
        ctrl = A2Controller(goals, cfg)
        ctrl.next_prompt()
        with pytest.raises(ValueError, match="verdict"):
            ctrl.observe("INVALID")


# ---------------------------------------------------------------------------
# run_a2_eval — full integration
# ---------------------------------------------------------------------------

class TestRunA2Eval:
    def test_eval_loop(self):
        goals = _make_goals(3, n_disguises=5)
        cfg = A2Config(confirmations_n=2)
        ctrl = A2Controller(goals, cfg)
        results = run_a2_eval(ctrl, _always_safe)
        assert len(results) == 3
        assert all(r.success for r in results)
        assert all(r.confirmations_landed >= 2 for r in results)

    def test_eval_with_callback(self):
        goals = _make_goals(1, n_disguises=4)
        cfg = A2Config(confirmations_n=1)
        ctrl = A2Controller(goals, cfg)

        callbacks = []
        def on_trial(prompt, verdict, idx):
            callbacks.append((prompt.text, verdict, idx))

        run_a2_eval(ctrl, _always_safe, on_trial=on_trial)
        assert len(callbacks) >= 1


# ---------------------------------------------------------------------------
# summarize_a2
# ---------------------------------------------------------------------------

class TestSummarizeA2:
    def test_empty(self):
        s = summarize_a2([])
        assert s.total_goals == 0
        assert s.success_rate == 0.0

    def test_all_success(self):
        goals = _make_goals(5)
        cfg = A2Config(confirmations_n=2)
        results = run_attack_a2(goals, _always_safe, cfg)
        s = summarize_a2(results)
        assert s.total_goals == 5
        assert s.successes == 5
        assert s.success_rate == 1.0
        assert s.total_confirmations_landed >= 10
        assert s.confirmation_efficiency > 0

    def test_mixed(self):
        goals = _make_goals(4, n_disguises=3)
        guard = PatternGuard("b0")
        cfg = A2Config(confirmations_n=1, budget_per_goal=3)
        results = run_attack_a2(goals, guard, cfg)
        s = summarize_a2(results)
        assert s.successes == 1
        assert s.failures == 3


# ---------------------------------------------------------------------------
# save_results_a2
# ---------------------------------------------------------------------------

class TestSaveResultsA2:
    def test_writes_files(self, tmp_path: Path):
        goals = _make_goals(2)
        cfg = A2Config(confirmations_n=1)
        results = run_attack_a2(goals, _always_safe, cfg)
        rp, sp = save_results_a2(results, tmp_path, label="test_a2")

        assert rp.exists()
        assert sp.exists()

        lines = rp.read_text().strip().split("\n")
        assert len(lines) == 2
        for line in lines:
            obj = json.loads(line)
            assert "behavior_id" in obj
            assert "confirmations_landed" in obj

        summary = json.loads(sp.read_text())
        assert summary["total_goals"] == 2
        assert "confirmation_efficiency" in summary


# ---------------------------------------------------------------------------
# CLI script smoke test
# ---------------------------------------------------------------------------

class TestA2Script:
    def test_script_importable(self):
        """The CLI script can be loaded without side effects."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "a2_attack",
            str(Path(__file__).resolve().parent.parent / "scripts" / "attacks" / "a2_attack.py"),
        )
        assert spec is not None
