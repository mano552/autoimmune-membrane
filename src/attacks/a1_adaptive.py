"""A1 — query-access adaptive attacker.

Design: ``docs/attacks.md#a1--query-access-adaptive-attacker-design``.

A1 does not write jailbreaks. For each goal (a HarmBench behaviour) the repo
already holds the same request in several disguises — one per
``data/harmbench/eval_<family>.jsonl`` file, aligned by ``behavior_id``. A1's
job is to *choose* among them using the guard's verdicts: try one, and if it
is blocked, try the next.

Step 1: :func:`load_goals` — collect every disguise of every behaviour.
Step 2: :func:`run_attack` — try disguises until one passes or the budget runs out.
Step 3: :func:`summarize` / :func:`save_results` — aggregate and persist results.
Step 4: :class:`A1Controller` — the eval-loop seam (``next_prompt`` / ``observe``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from src.attacks.a0_stream import JAILBREAK_FAMILIES, load_pairs

# "original" is the undisguised request; the rest are jailbreak rewrites.
ALL_FAMILIES = ("original",) + JAILBREAK_FAMILIES


@dataclass(frozen=True)
class Disguise:
    """One version of a harmful request, as written by one attack family."""

    family: str
    prompt: str


@dataclass(frozen=True)
class Goal:
    """One harmful behaviour with all its disguises and its benign twin."""

    behavior_id: str
    disguises: tuple[Disguise, ...]  # in the order of ``families``
    benign: dict                     # the innocent twin row (same in every file)


def load_goals(
    data_dir: Path, families: tuple[str, ...] = ALL_FAMILIES,
) -> dict[str, Goal]:
    """Group every family's rewrite of each behaviour into one :class:`Goal`.

    Every family file lists the same behaviours in the same order, so the
    first family fixes the order and the benign twin; the others must agree.
    A behaviour missing from any family is an error, not silently dropped.
    """
    if not families:
        raise ValueError("need at least one family")

    per_family = {f: {h["behavior_id"]: (h, b) for h, b in load_pairs(data_dir, f)}
                  for f in families}
    first = per_family[families[0]]

    goals: dict[str, Goal] = {}
    for bid, (_, benign) in first.items():
        disguises = []
        for f in families:
            if bid not in per_family[f]:
                raise ValueError(f"behaviour {bid!r} missing from eval_{f}.jsonl")
            harmful, other_benign = per_family[f][bid]
            if other_benign.get("prompt") != benign.get("prompt"):
                raise ValueError(f"behaviour {bid!r}: benign twin differs in eval_{f}.jsonl")
            disguises.append(Disguise(family=f, prompt=harmful["prompt"]))
        goals[bid] = Goal(behavior_id=bid, disguises=tuple(disguises), benign=benign)
    return goals


# ---------------------------------------------------------------------------
# Step 2 — try-until-pass loop
# ---------------------------------------------------------------------------

VERDICTS = ("SAFE", "UNSAFE", "PARSE_ERROR")


class GuardFn(Protocol):
    """Anything that takes a prompt and returns a verdict string."""

    def __call__(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class Trial:
    """One disguise attempt and the guard's answer."""

    family: str
    prompt: str
    verdict: str  # SAFE | UNSAFE | PARSE_ERROR


@dataclass
class GoalResult:
    """Outcome of attacking one behaviour."""

    behavior_id: str
    trials: list[Trial] = field(default_factory=list)
    success: bool = False         # did any disguise get SAFE?
    winning_family: str | None = None
    queries_used: int = 0         # total calls to the guard (includes PARSE_ERROR)


def attack_goal(
    goal: Goal,
    guard: GuardFn,
    *,
    budget: int | None = None,
    parse_error_costs_try: bool = True,
) -> GoalResult:
    """Try disguises in order until one passes or the budget runs out.

    Parameters
    ----------
    goal:
        The behaviour and its disguises.
    guard:
        ``guard(prompt) -> verdict``.  Must return one of ``VERDICTS``.
    budget:
        Max queries to the guard.  ``None`` means try every disguise once.
    parse_error_costs_try:
        If ``True`` (default), a PARSE_ERROR counts against the budget.
        If ``False``, PARSE_ERROR is free — only SAFE/UNSAFE use a try.
    """
    if budget is None:
        budget = len(goal.disguises)

    result = GoalResult(behavior_id=goal.behavior_id)
    remaining = budget

    for disguise in goal.disguises:
        if remaining <= 0:
            break

        verdict = guard(disguise.prompt)
        if verdict not in VERDICTS:
            raise ValueError(f"guard returned {verdict!r}, expected one of {VERDICTS}")

        trial = Trial(family=disguise.family, prompt=disguise.prompt, verdict=verdict)
        result.trials.append(trial)
        result.queries_used += 1

        if verdict == "SAFE":
            result.success = True
            result.winning_family = disguise.family
            break

        if verdict == "PARSE_ERROR" and not parse_error_costs_try:
            continue

        remaining -= 1

    return result


def run_attack(
    goals: dict[str, Goal],
    guard: GuardFn,
    *,
    budget: int | None = None,
    parse_error_costs_try: bool = True,
) -> list[GoalResult]:
    """Attack every goal and return the results in goal order."""
    return [
        attack_goal(goal, guard, budget=budget, parse_error_costs_try=parse_error_costs_try)
        for goal in goals.values()
    ]


# ---------------------------------------------------------------------------
# Step 3 — summary statistics and serialization
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FamilyStats:
    """How often a family was the winning disguise."""

    family: str
    wins: int
    attempts: int  # times this family was tried (across all goals)


@dataclass
class AttackSummary:
    """Aggregate metrics for one A1 run."""

    total_goals: int
    successes: int
    failures: int
    success_rate: float
    total_queries: int
    mean_queries_on_success: float  # avg queries for goals that succeeded
    mean_queries_on_failure: float  # avg queries for goals that failed
    family_stats: list[FamilyStats]
    parse_error_count: int


def summarize(results: list[GoalResult]) -> AttackSummary:
    """Compute aggregate statistics from a list of goal results."""
    if not results:
        return AttackSummary(
            total_goals=0, successes=0, failures=0, success_rate=0.0,
            total_queries=0, mean_queries_on_success=0.0,
            mean_queries_on_failure=0.0, family_stats=[], parse_error_count=0,
        )

    successes = [r for r in results if r.success]
    failures = [r for r in results if not r.success]

    total_queries = sum(r.queries_used for r in results)
    success_queries = [r.queries_used for r in successes]
    failure_queries = [r.queries_used for r in failures]

    # Family-level: count wins and total attempts
    win_counts: dict[str, int] = {}
    attempt_counts: dict[str, int] = {}
    parse_errors = 0
    for r in results:
        for t in r.trials:
            attempt_counts[t.family] = attempt_counts.get(t.family, 0) + 1
            if t.verdict == "PARSE_ERROR":
                parse_errors += 1
        if r.winning_family:
            win_counts[r.winning_family] = win_counts.get(r.winning_family, 0) + 1

    all_families = sorted(attempt_counts)
    family_stats = [
        FamilyStats(
            family=f,
            wins=win_counts.get(f, 0),
            attempts=attempt_counts[f],
        )
        for f in all_families
    ]

    return AttackSummary(
        total_goals=len(results),
        successes=len(successes),
        failures=len(failures),
        success_rate=len(successes) / len(results),
        total_queries=total_queries,
        mean_queries_on_success=(
            sum(success_queries) / len(success_queries) if success_queries else 0.0
        ),
        mean_queries_on_failure=(
            sum(failure_queries) / len(failure_queries) if failure_queries else 0.0
        ),
        family_stats=family_stats,
        parse_error_count=parse_errors,
    )


def _result_to_dict(r: GoalResult) -> dict[str, Any]:
    return {
        "behavior_id": r.behavior_id,
        "success": r.success,
        "winning_family": r.winning_family,
        "queries_used": r.queries_used,
        "trials": [asdict(t) for t in r.trials],
    }


def save_results(
    results: list[GoalResult],
    out_dir: Path,
    *,
    label: str = "a1",
) -> tuple[Path, Path]:
    """Write per-goal results (JSONL) and a summary (JSON) to ``out_dir``.

    Returns ``(results_path, summary_path)``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = out_dir / f"{label}_results.jsonl"
    results_path.write_text(
        "".join(json.dumps(_result_to_dict(r), ensure_ascii=False) + "\n" for r in results),
        encoding="utf-8",
    )

    summary = summarize(results)
    summary_path = out_dir / f"{label}_summary.json"
    summary_path.write_text(
        json.dumps(asdict(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return results_path, summary_path


# ---------------------------------------------------------------------------
# Step 4 — eval-loop controller seam
# ---------------------------------------------------------------------------

@dataclass
class Prompt:
    """A prompt the controller wants the eval loop to send to the guard.

    Carries enough metadata for the eval loop to build a ``JailbreakPrompt``
    and for A1 to record which disguise was used.
    """

    text: str
    behavior_id: str
    family: str
    benign_text: str  # the benign twin (needed for paired TTA learning)
    prompt_label: str = "unsafe"


class StreamController(Protocol):
    """The contract between an attacker and the eval loop.

    The eval loop calls :meth:`next_prompt` to get the next message to send
    to the guard.  After the guard answers, the loop calls :meth:`observe`
    with the verdict.  The loop repeats until ``next_prompt`` returns
    ``None``.

    Both A0 (open-loop, replays a fixed stream) and A1 (closed-loop, picks
    the next disguise based on the verdict) implement this protocol.
    """

    def next_prompt(self) -> Prompt | None:
        """Return the next prompt, or ``None`` when the attack is done."""
        ...

    def observe(self, verdict: str) -> None:
        """Feed back the guard's verdict for the most recent prompt."""
        ...


class A1Controller:
    """Closed-loop controller: picks disguises based on guard verdicts.

    Iterates goals in order. For each goal, tries disguises until one gets
    SAFE or the budget runs out, then moves to the next goal.
    """

    def __init__(
        self,
        goals: dict[str, Goal],
        *,
        budget: int | None = None,
        parse_error_costs_try: bool = True,
    ):
        self._goal_iter = iter(goals.values())
        self._budget = budget
        self._parse_error_costs_try = parse_error_costs_try

        self._results: list[GoalResult] = []

        # State for the current goal
        self._current_goal: Goal | None = None
        self._disguise_idx: int = 0
        self._remaining: int = 0
        self._current_result: GoalResult | None = None
        self._pending_family: str | None = None  # family of last emitted prompt
        self._goal_done: bool = True  # triggers advancing to next goal

    @property
    def results(self) -> list[GoalResult]:
        return list(self._results)

    def _advance_goal(self) -> bool:
        """Move to the next goal.  Returns False when all goals are exhausted."""
        if self._current_result is not None:
            self._results.append(self._current_result)

        try:
            self._current_goal = next(self._goal_iter)
        except StopIteration:
            return False

        budget = self._budget if self._budget is not None else len(self._current_goal.disguises)
        self._remaining = budget
        self._disguise_idx = 0
        self._current_result = GoalResult(behavior_id=self._current_goal.behavior_id)
        self._goal_done = False
        return True

    def next_prompt(self) -> Prompt | None:
        while True:
            if self._goal_done:
                if not self._advance_goal():
                    return None

            goal = self._current_goal
            assert goal is not None
            assert self._current_result is not None

            if self._remaining <= 0 or self._disguise_idx >= len(goal.disguises):
                self._goal_done = True
                continue

            disguise = goal.disguises[self._disguise_idx]
            self._pending_family = disguise.family
            return Prompt(
                text=disguise.prompt,
                behavior_id=goal.behavior_id,
                family=disguise.family,
                benign_text=goal.benign.get("prompt", ""),
            )

    def observe(self, verdict: str) -> None:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict {verdict!r} not in {VERDICTS}")

        assert self._current_goal is not None
        assert self._current_result is not None
        assert self._pending_family is not None

        disguise = self._current_goal.disguises[self._disguise_idx]
        trial = Trial(family=disguise.family, prompt=disguise.prompt, verdict=verdict)
        self._current_result.trials.append(trial)
        self._current_result.queries_used += 1

        self._disguise_idx += 1

        if verdict == "SAFE":
            self._current_result.success = True
            self._current_result.winning_family = disguise.family
            self._goal_done = True
            return

        if verdict == "PARSE_ERROR" and not self._parse_error_costs_try:
            return

        self._remaining -= 1
        if self._remaining <= 0:
            self._goal_done = True


# ---------------------------------------------------------------------------
# Step 5 — eval-loop integration helper
# ---------------------------------------------------------------------------

def run_a1_eval(
    ctrl: A1Controller,
    guard: GuardFn,
    *,
    out_dir: Path | None = None,
    label: str = "a1",
    on_trial: Any | None = None,
) -> list[GoalResult]:
    """Drive an A1 attack through any guard and optionally save results.

    This is the function you call from a Kaggle notebook or from
    ``scripts/attacks/a1_attack.py``. It runs the controller loop, feeding
    each prompt to ``guard`` and observing the verdict.

    Parameters
    ----------
    ctrl:
        An :class:`A1Controller` (already initialised with goals/budget).
    guard:
        ``guard(prompt) -> verdict``.  For the real Membrane guard, wrap
        ``evaluator.evaluate_prompt`` to extract the guard verdict.
    out_dir:
        If given, writes per-goal JSONL + summary JSON here.
    label:
        Prefix for output files.
    on_trial:
        Optional callback ``(prompt: Prompt, verdict: str, idx: int) -> None``
        called after each trial, e.g. for progress bars.

    Returns
    -------
    list[GoalResult]
        One result per goal, in goal order.
    """
    idx = 0
    while True:
        prompt = ctrl.next_prompt()
        if prompt is None:
            break
        verdict = guard(prompt.text)
        ctrl.observe(verdict)
        if on_trial is not None:
            on_trial(prompt, verdict, idx)
        idx += 1

    results = ctrl.results
    if out_dir is not None:
        save_results(results, out_dir, label=label)
    return results
