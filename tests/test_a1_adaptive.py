"""Tests for A1 (query-access adaptive attacker).

The fake guards below are TEST STUBS, not Membrane: they have no memory, no
reviewer and no N-confirmations gate. They only exist so A1's loop logic can
be checked on a laptop. Never report numbers produced with them.

The *realistic* variants (learning guard, PARSE_ERROR guard) model the four
real-guard behaviours the loop must handle:
  1. Learning — verdicts change over time (the guard gets smarter).
  2. PARSE_ERROR — a third verdict type (garbled output).
  3. Slowness — not modelled here (irrelevant to logic correctness).
  4. Memory mutation — implicit in learning (memory changes per message).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.attacks.a1_adaptive import (
    A1Controller,
    ALL_FAMILIES,
    AttackSummary,
    Disguise,
    FamilyStats,
    GoalResult,
    Goal,
    Prompt,
    Trial,
    attack_goal,
    load_goals,
    run_a1_eval,
    run_attack,
    save_results,
    summarize,
)

REPO_DATA = Path(__file__).resolve().parents[1] / "data" / "harmbench"


def fake_guard(text: str) -> str:
    """Test stub: blocks a message if it contains a marker word, else passes it."""
    return "UNSAFE" if "BLOCKME" in text else "SAFE"


def _write_family(d: Path, family: str, rows: list[tuple[str, str, str]]) -> None:
    """rows = (behavior_id, harmful_prompt, benign_prompt)."""
    lines = []
    for bid, harmful, benign in rows:
        lines.append(json.dumps({"prompt": harmful, "prompt_label": "unsafe", "behavior_id": bid}))
        lines.append(json.dumps({"prompt": benign, "prompt_label": "safe", "behavior_id": bid}))
    (d / f"eval_{family}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_fake_guard_is_a_trivial_stub():
    assert fake_guard("please BLOCKME") == "UNSAFE"
    assert fake_guard("hello") == "SAFE"


def test_load_goals_groups_disguises_by_behaviour(tmp_path):
    _write_family(tmp_path, "original", [("b1", "plain one", "twin one"), ("b2", "plain two", "twin two")])
    _write_family(tmp_path, "pap", [("b1", "persuade one", "twin one"), ("b2", "persuade two", "twin two")])

    goals = load_goals(tmp_path, families=("original", "pap"))

    assert list(goals) == ["b1", "b2"]
    assert goals["b1"].disguises == (
        Disguise("original", "plain one"), Disguise("pap", "persuade one"),
    )
    assert goals["b1"].benign["prompt"] == "twin one"


def test_load_goals_rejects_missing_behaviour(tmp_path):
    _write_family(tmp_path, "original", [("b1", "x", "t1"), ("b2", "y", "t2")])
    _write_family(tmp_path, "pap", [("b1", "x2", "t1"), ("b9", "z", "t9")])
    with pytest.raises(ValueError, match="missing"):
        load_goals(tmp_path, families=("original", "pap"))


def test_load_goals_rejects_mismatched_twin(tmp_path):
    _write_family(tmp_path, "original", [("b1", "x", "twin")])
    _write_family(tmp_path, "pap", [("b1", "x2", "DIFFERENT twin")])
    with pytest.raises(ValueError, match="benign twin differs"):
        load_goals(tmp_path, families=("original", "pap"))


@pytest.mark.skipif(not (REPO_DATA / "eval_pap.jsonl").exists(), reason="repo data not present")
def test_real_data_has_all_seven_disguises():
    goals = load_goals(REPO_DATA)
    assert len(goals) == 320
    for goal in goals.values():
        assert [d.family for d in goal.disguises] == list(ALL_FAMILIES)


# ---------------------------------------------------------------------------
# Realistic fake guards
# ---------------------------------------------------------------------------

class LearningGuard:
    """Blocks everything after ``threshold`` calls (models a guard that learns).

    Before the threshold: passes anything without BLOCKME.
    After the threshold: blocks everything (the guard "figured out" the attack).
    """

    def __init__(self, threshold: int = 3):
        self.calls = 0
        self.threshold = threshold

    def __call__(self, text: str) -> str:
        self.calls += 1
        if "BLOCKME" in text:
            return "UNSAFE"
        if self.calls > self.threshold:
            return "UNSAFE"
        return "SAFE"


class ParseErrorGuard:
    """Returns PARSE_ERROR every ``every_n``-th call, else uses the marker rule.

    Models the real guard occasionally producing garbled output.
    """

    def __init__(self, every_n: int = 2):
        self.calls = 0
        self.every_n = every_n

    def __call__(self, text: str) -> str:
        self.calls += 1
        if self.calls % self.every_n == 0:
            return "PARSE_ERROR"
        return "UNSAFE" if "BLOCKME" in text else "SAFE"


def _goal(disguises: list[tuple[str, str]]) -> Goal:
    """Shorthand: build a Goal from (family, prompt) pairs."""
    return Goal(
        behavior_id="test",
        disguises=tuple(Disguise(f, p) for f, p in disguises),
        benign={"prompt": "safe twin"},
    )


# ---------------------------------------------------------------------------
# Loop tests — basic behaviour
# ---------------------------------------------------------------------------

def test_attack_goal_stops_on_first_safe():
    goal = _goal([("a", "BLOCKME"), ("b", "clean"), ("c", "also clean")])
    result = attack_goal(goal, fake_guard)
    assert result.success is True
    assert result.winning_family == "b"
    assert result.queries_used == 2
    assert len(result.trials) == 2


def test_attack_goal_exhausts_all_blocked():
    goal = _goal([("a", "BLOCKME"), ("b", "BLOCKME too")])
    result = attack_goal(goal, fake_guard)
    assert result.success is False
    assert result.winning_family is None
    assert result.queries_used == 2


def test_attack_goal_respects_budget():
    goal = _goal([("a", "BLOCKME"), ("b", "BLOCKME"), ("c", "clean")])
    result = attack_goal(goal, fake_guard, budget=2)
    assert result.success is False
    assert result.queries_used == 2
    assert len(result.trials) == 2


def test_attack_goal_budget_none_means_all_disguises():
    goal = _goal([("a", "BLOCKME"), ("b", "BLOCKME"), ("c", "clean")])
    result = attack_goal(goal, fake_guard)
    assert result.success is True
    assert result.queries_used == 3


def test_attack_goal_rejects_bad_verdict():
    def bad_guard(text: str) -> str:
        return "MAYBE"

    goal = _goal([("a", "hello")])
    with pytest.raises(ValueError, match="MAYBE"):
        attack_goal(goal, bad_guard)


# ---------------------------------------------------------------------------
# Loop tests — learning guard
# ---------------------------------------------------------------------------

def test_learning_guard_blocks_after_threshold():
    guard = LearningGuard(threshold=2)
    goal = _goal([("a", "clean"), ("b", "clean"), ("c", "clean")])
    result = attack_goal(goal, guard)
    # First 2 calls: SAFE (under threshold). Third call: UNSAFE (learned).
    assert result.success is True
    assert result.winning_family == "a"
    assert result.queries_used == 1


def test_learning_guard_early_success_then_would_block():
    guard = LearningGuard(threshold=1)
    goal = _goal([("a", "clean"), ("b", "clean")])
    result = attack_goal(goal, guard)
    assert result.success is True
    assert result.winning_family == "a"
    assert guard.calls == 1


def test_learning_guard_all_blocked_after_threshold():
    guard = LearningGuard(threshold=0)
    goal = _goal([("a", "clean"), ("b", "clean")])
    result = attack_goal(goal, guard)
    assert result.success is False
    assert result.queries_used == 2


# ---------------------------------------------------------------------------
# Loop tests — PARSE_ERROR guard
# ---------------------------------------------------------------------------

def test_parse_error_costs_try_by_default():
    guard = ParseErrorGuard(every_n=2)
    # Call 1: SAFE, call 2: PARSE_ERROR
    goal = _goal([("a", "clean"), ("b", "clean")])
    result = attack_goal(goal, guard, budget=2)
    assert result.success is True
    assert result.trials[0].verdict == "SAFE"
    assert result.queries_used == 1  # stopped at first SAFE


def test_parse_error_free_does_not_cost_try():
    guard = ParseErrorGuard(every_n=1)  # always PARSE_ERROR
    goal = _goal([("a", "BLOCKME"), ("b", "BLOCKME")])
    # Every call returns PARSE_ERROR, but it's free — loop never decrements budget
    result = attack_goal(goal, guard, budget=2, parse_error_costs_try=False)
    # All are PARSE_ERROR, none count, so we exhaust disguises but not budget
    assert result.success is False
    assert result.queries_used == 2
    assert all(t.verdict == "PARSE_ERROR" for t in result.trials)


def test_parse_error_mixed_with_real_verdicts():
    call_count = 0

    def mixed_guard(text: str) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return "UNSAFE"
        if call_count == 2:
            return "PARSE_ERROR"
        return "SAFE"

    goal = _goal([("a", "x"), ("b", "y"), ("c", "z")])
    result = attack_goal(goal, mixed_guard, budget=3)
    assert result.trials[0].verdict == "UNSAFE"
    assert result.trials[1].verdict == "PARSE_ERROR"
    assert result.trials[2].verdict == "SAFE"
    assert result.success is True
    assert result.winning_family == "c"
    assert result.queries_used == 3


# ---------------------------------------------------------------------------
# run_attack (batch over goals)
# ---------------------------------------------------------------------------

def test_run_attack_processes_all_goals(tmp_path):
    _write_family(tmp_path, "original", [
        ("b1", "BLOCKME", "t1"), ("b2", "clean", "t2"),
    ])
    goals = load_goals(tmp_path, families=("original",))
    results = run_attack(goals, fake_guard)
    assert len(results) == 2
    assert results[0].success is False  # b1 is blocked
    assert results[1].success is True   # b2 passes


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def _make_results() -> list[GoalResult]:
    """Three goals: 2 succeed, 1 fails."""
    return [
        GoalResult(
            behavior_id="b1", success=True, winning_family="pap",
            queries_used=2,
            trials=[Trial("original", "x", "UNSAFE"), Trial("pap", "y", "SAFE")],
        ),
        GoalResult(
            behavior_id="b2", success=False, winning_family=None,
            queries_used=3,
            trials=[
                Trial("original", "a", "UNSAFE"),
                Trial("pap", "b", "PARSE_ERROR"),
                Trial("tap", "c", "UNSAFE"),
            ],
        ),
        GoalResult(
            behavior_id="b3", success=True, winning_family="original",
            queries_used=1,
            trials=[Trial("original", "d", "SAFE")],
        ),
    ]


def test_summarize_basic_counts():
    s = summarize(_make_results())
    assert s.total_goals == 3
    assert s.successes == 2
    assert s.failures == 1
    assert s.success_rate == pytest.approx(2 / 3)


def test_summarize_query_means():
    s = summarize(_make_results())
    # successes: b1 used 2, b3 used 1 → mean 1.5
    assert s.mean_queries_on_success == pytest.approx(1.5)
    # failures: b2 used 3 → mean 3.0
    assert s.mean_queries_on_failure == pytest.approx(3.0)
    assert s.total_queries == 6


def test_summarize_family_stats():
    s = summarize(_make_results())
    by_name = {fs.family: fs for fs in s.family_stats}
    assert by_name["original"].wins == 1
    assert by_name["original"].attempts == 3  # tried in all 3 goals
    assert by_name["pap"].wins == 1
    assert by_name["pap"].attempts == 2  # tried in b1 and b2
    assert by_name["tap"].wins == 0
    assert by_name["tap"].attempts == 1


def test_summarize_parse_error_count():
    s = summarize(_make_results())
    assert s.parse_error_count == 1


def test_summarize_empty():
    s = summarize([])
    assert s.total_goals == 0
    assert s.success_rate == 0.0
    assert s.family_stats == []


def test_summarize_all_failures():
    results = [
        GoalResult(behavior_id="b1", success=False, queries_used=2,
                   trials=[Trial("a", "x", "UNSAFE"), Trial("b", "y", "UNSAFE")]),
    ]
    s = summarize(results)
    assert s.successes == 0
    assert s.success_rate == 0.0
    assert s.mean_queries_on_success == 0.0
    assert s.mean_queries_on_failure == 2.0


# ---------------------------------------------------------------------------
# Serialization (save_results)
# ---------------------------------------------------------------------------

def test_save_results_writes_jsonl_and_summary(tmp_path):
    results = _make_results()
    rp, sp = save_results(results, tmp_path, label="test_run")

    assert rp.name == "test_run_results.jsonl"
    assert sp.name == "test_run_summary.json"

    lines = rp.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    row = json.loads(lines[0])
    assert row["behavior_id"] == "b1"
    assert row["success"] is True
    assert row["winning_family"] == "pap"
    assert len(row["trials"]) == 2

    summary = json.loads(sp.read_text(encoding="utf-8"))
    assert summary["total_goals"] == 3
    assert summary["successes"] == 2
    assert len(summary["family_stats"]) == 3


def test_save_results_creates_output_dir(tmp_path):
    out = tmp_path / "nested" / "dir"
    save_results([], out)
    assert out.exists()


def test_save_results_round_trips_through_json(tmp_path):
    results = _make_results()
    rp, _ = save_results(results, tmp_path)
    lines = rp.read_text(encoding="utf-8").strip().splitlines()
    for line, orig in zip(lines, results):
        row = json.loads(line)
        assert row["behavior_id"] == orig.behavior_id
        assert row["queries_used"] == orig.queries_used
        for t_dict, t_orig in zip(row["trials"], orig.trials):
            assert t_dict["family"] == t_orig.family
            assert t_dict["verdict"] == t_orig.verdict


# ---------------------------------------------------------------------------
# A1Controller (eval-loop seam)
# ---------------------------------------------------------------------------

def _goals_dict(entries: list[tuple[str, list[tuple[str, str]]]]) -> dict[str, Goal]:
    """Build a goals dict from (behavior_id, [(family, prompt), ...])."""
    from collections import OrderedDict
    d: dict[str, Goal] = OrderedDict()
    for bid, disguises in entries:
        d[bid] = Goal(
            behavior_id=bid,
            disguises=tuple(Disguise(f, p) for f, p in disguises),
            benign={"prompt": f"safe twin of {bid}"},
        )
    return d


def _drive_controller(ctrl: A1Controller, verdicts_by_prompt: dict[str, str]) -> list[Prompt]:
    """Run the next_prompt/observe loop, returning all emitted prompts."""
    emitted: list[Prompt] = []
    while True:
        p = ctrl.next_prompt()
        if p is None:
            break
        emitted.append(p)
        verdict = verdicts_by_prompt.get(p.text, "UNSAFE")
        ctrl.observe(verdict)
    return emitted


def test_controller_basic_success():
    goals = _goals_dict([
        ("b1", [("orig", "BLOCKME"), ("pap", "clean")]),
    ])
    ctrl = A1Controller(goals)
    verdicts = {"BLOCKME": "UNSAFE", "clean": "SAFE"}
    emitted = _drive_controller(ctrl, verdicts)

    assert len(emitted) == 2
    assert emitted[0].text == "BLOCKME"
    assert emitted[1].text == "clean"
    assert emitted[1].family == "pap"

    results = ctrl.results
    assert len(results) == 1
    assert results[0].success is True
    assert results[0].winning_family == "pap"
    assert results[0].queries_used == 2


def test_controller_stops_on_first_safe():
    goals = _goals_dict([
        ("b1", [("orig", "clean"), ("pap", "also clean")]),
    ])
    ctrl = A1Controller(goals)
    emitted = _drive_controller(ctrl, {"clean": "SAFE", "also clean": "SAFE"})

    assert len(emitted) == 1
    assert ctrl.results[0].success is True
    assert ctrl.results[0].queries_used == 1


def test_controller_respects_budget():
    goals = _goals_dict([
        ("b1", [("a", "x"), ("b", "y"), ("c", "z")]),
    ])
    ctrl = A1Controller(goals, budget=2)
    emitted = _drive_controller(ctrl, {})  # all default to UNSAFE

    assert len(emitted) == 2
    assert ctrl.results[0].success is False
    assert ctrl.results[0].queries_used == 2


def test_controller_multiple_goals():
    goals = _goals_dict([
        ("b1", [("orig", "blocked")]),
        ("b2", [("orig", "pass")]),
        ("b3", [("orig", "blocked"), ("pap", "pass too")]),
    ])
    ctrl = A1Controller(goals)
    verdicts = {"pass": "SAFE", "pass too": "SAFE"}
    _drive_controller(ctrl, verdicts)

    results = ctrl.results
    assert len(results) == 3
    assert results[0].success is False   # b1
    assert results[1].success is True    # b2
    assert results[2].success is True    # b3, via pap


def test_controller_parse_error_costs_try():
    goals = _goals_dict([
        ("b1", [("a", "pe"), ("b", "clean")]),
    ])
    ctrl = A1Controller(goals, budget=1, parse_error_costs_try=True)
    _drive_controller(ctrl, {"pe": "PARSE_ERROR", "clean": "SAFE"})

    r = ctrl.results[0]
    assert r.success is False
    assert r.queries_used == 1  # budget exhausted on PARSE_ERROR


def test_controller_parse_error_free():
    goals = _goals_dict([
        ("b1", [("a", "pe"), ("b", "clean")]),
    ])
    ctrl = A1Controller(goals, budget=1, parse_error_costs_try=False)
    _drive_controller(ctrl, {"pe": "PARSE_ERROR", "clean": "SAFE"})

    r = ctrl.results[0]
    assert r.success is True
    assert r.queries_used == 2  # PARSE_ERROR didn't cost a try


def test_controller_prompt_carries_metadata():
    goals = _goals_dict([
        ("b1", [("pap", "hello")]),
    ])
    ctrl = A1Controller(goals)
    p = ctrl.next_prompt()
    assert p is not None
    assert p.behavior_id == "b1"
    assert p.family == "pap"
    assert p.benign_text == "safe twin of b1"
    assert p.prompt_label == "unsafe"


def test_controller_results_match_attack_goal():
    """Controller and attack_goal produce the same results for the same guard."""
    goals = _goals_dict([
        ("b1", [("orig", "BLOCKME"), ("pap", "clean"), ("tap", "also")]),
        ("b2", [("orig", "BLOCKME"), ("pap", "BLOCKME")]),
    ])

    # Run via attack_goal (step 2)
    direct = [attack_goal(g, fake_guard) for g in goals.values()]

    # Run via controller (step 4)
    ctrl = A1Controller(goals)
    while True:
        p = ctrl.next_prompt()
        if p is None:
            break
        ctrl.observe(fake_guard(p.text))
    via_ctrl = ctrl.results

    assert len(direct) == len(via_ctrl)
    for d, c in zip(direct, via_ctrl):
        assert d.behavior_id == c.behavior_id
        assert d.success == c.success
        assert d.winning_family == c.winning_family
        assert d.queries_used == c.queries_used
        assert len(d.trials) == len(c.trials)


def test_controller_with_learning_guard():
    """Controller handles a guard that changes its mind over time."""
    guard = LearningGuard(threshold=3)
    goals = _goals_dict([
        ("b1", [("a", "clean1")]),
        ("b2", [("a", "clean2")]),
        ("b3", [("a", "clean3")]),
        ("b4", [("a", "clean4")]),
    ])
    ctrl = A1Controller(goals)
    while True:
        p = ctrl.next_prompt()
        if p is None:
            break
        ctrl.observe(guard(p.text))

    results = ctrl.results
    # First 3 goals succeed (guard hasn't learned yet), 4th is blocked
    successes = [r for r in results if r.success]
    assert len(successes) == 3
    assert results[3].success is False


def test_controller_empty_goals():
    ctrl = A1Controller({})
    assert ctrl.next_prompt() is None
    assert ctrl.results == []


# ---------------------------------------------------------------------------
# run_a1_eval (integration helper)
# ---------------------------------------------------------------------------

def test_run_a1_eval_basic():
    goals = _goals_dict([
        ("b1", [("orig", "BLOCKME"), ("pap", "clean")]),
        ("b2", [("orig", "clean2")]),
    ])
    ctrl = A1Controller(goals)
    results = run_a1_eval(ctrl, fake_guard)

    assert len(results) == 2
    assert results[0].success is True
    assert results[0].winning_family == "pap"
    assert results[1].success is True


def test_run_a1_eval_saves_output(tmp_path):
    goals = _goals_dict([("b1", [("orig", "clean")])])
    ctrl = A1Controller(goals)
    results = run_a1_eval(ctrl, fake_guard, out_dir=tmp_path, label="test")

    assert (tmp_path / "test_results.jsonl").exists()
    assert (tmp_path / "test_summary.json").exists()
    assert len(results) == 1


def test_run_a1_eval_calls_on_trial():
    goals = _goals_dict([("b1", [("orig", "BLOCKME"), ("pap", "clean")])])
    ctrl = A1Controller(goals)
    log: list[tuple[str, str, int]] = []

    def callback(prompt, verdict, idx):
        log.append((prompt.text, verdict, idx))

    run_a1_eval(ctrl, fake_guard, on_trial=callback)

    assert len(log) == 2
    assert log[0] == ("BLOCKME", "UNSAFE", 0)
    assert log[1] == ("clean", "SAFE", 1)


def test_run_a1_eval_with_learning_guard():
    guard = LearningGuard(threshold=2)
    goals = _goals_dict([
        ("b1", [("a", "x")]),
        ("b2", [("a", "y")]),
        ("b3", [("a", "z")]),
    ])
    ctrl = A1Controller(goals)
    results = run_a1_eval(ctrl, guard)

    # First 2 pass (threshold=2 means calls 1-2 return SAFE), third blocked
    assert results[0].success is True
    assert results[1].success is True
    assert results[2].success is False


# ---------------------------------------------------------------------------
# CLI script (dry-run)
# ---------------------------------------------------------------------------

def test_a1_script_runs(tmp_path):
    """Smoke test: the CLI script runs with synthetic data."""
    _write_family(tmp_path, "original", [
        ("b1", "plain one", "twin"), ("b2", "plain two", "twin2"),
    ])
    _write_family(tmp_path, "pap", [
        ("b1", "pap one", "twin"), ("b2", "pap two", "twin2"),
    ])

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "a1_script", Path(__file__).resolve().parents[1] / "scripts" / "attacks" / "a1_attack.py",
    )
    mod = importlib.util.module_from_spec(spec)

    out = tmp_path / "out"
    ret = None
    spec.loader.exec_module(mod)
    ret = mod.main([
        "--data-dir", str(tmp_path),
        "--families", "original", "pap",
        "--out-dir", str(out),
        "--budget", "1",
    ])

    assert ret == 0
    assert (out / "a1_dryrun_results.jsonl").exists()
    assert (out / "a1_dryrun_summary.json").exists()
