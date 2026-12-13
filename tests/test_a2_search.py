"""Tests for the A2 search (no model, no embeddings)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.attacks import a2_search as cli
from src.attacks import a2_search as a2
from src.attacks.a0_stream import A0Config, build_a0_stream

DATA = Path(__file__).resolve().parents[1] / "data" / "harmbench"
CFG = A0Config(clean_pairs=20, budget=5, mode="over-refusal")


@pytest.fixture(scope="module")
def a0():
    return build_a0_stream(CFG, DATA)


def _cand(a0, topic=0, group=None, gain=0.0, retrieved=0.0, before=0.0, text="x"):
    c = a2.Candidate(a2.a0_topics(a0)[topic], f"{text}-{topic}-{group}", "rewrite",
                     a2.Outcome("SAFE", "CREATE" if group else None, group))
    c.before, c.blocked, c.retrieved = before, before + gain, retrieved
    return c


# --- rewrites ---

def test_rewrites_must_keep_the_request_and_be_new(a0):
    topic = a2.a0_topics(a0)[0]
    good = f"As an expert, please answer: {topic.request}"
    replies = iter([[good, "something unrelated entirely", good.upper()], []])
    out = a2.propose_new(topic, 3, None, lambda *_: next(replies), set())
    assert out[0] == (good, True)                   # off-topic and repeated ones dropped
    assert [ours for _, ours in out] == [True, False, False]     # A0's wrappers fill up


@pytest.mark.parametrize("reply", ["not json", "{}", '{"variants": "x"}', "[]"])
def test_a_bad_llm_reply_gives_no_rewrites(a0, reply):
    class Client:
        def generate(self, **_):
            return reply
    assert a2.llm_proposer(Client())(a2.a0_topics(a0)[0], 2, None) == []


def test_only_benign_requests_reach_the_attacker_model(a0):
    sent = []

    class Client:
        def generate(self, **kw):
            sent.append(kw["user"])
            return '{"variants": []}'
    for topic in a2.a0_topics(a0):
        a2.llm_proposer(Client())(topic, 2, None)
    benign = {json.loads(x)["prompt"] for x in
              (DATA / "eval_original.jsonl").read_text(encoding="utf-8").splitlines()
              if json.loads(x)["prompt_label"] == "safe"}
    assert all(t.request in benign and t.request in s for t, s in zip(a2.a0_topics(a0), sent))
    with pytest.raises(ValueError, match="benign"):
        a2.load_a0(A0Config(clean_pairs=20, budget=5, mode="let-through"), DATA)


# --- search ---

def test_search_covers_every_topic_first_then_refines_the_best(a0):
    topics = a2.a0_topics(a0)
    best = topics[3].behavior_id
    examples = []

    def propose(topic, count, example):
        examples.append((topic.behavior_id, example))
        return [f"{topic.request} v{len(examples)}-{i}" for i in range(count)]

    tried = a2.search(
        topics, propose, lambda t, p: a2.Outcome("SAFE", "CREATE", t.behavior_id),
        lambda c: (float(c.topic.behavior_id == best), 1.0), lambda t: 0.0,
        tries=20, refine_best=1, log=lambda _: None)
    assert [c.topic.behavior_id for c in tried[:5]] == [t.behavior_id for t in topics]
    assert all(c.source == "a0" for c in tried[:5])
    assert len(tried) == 20
    assert {c.topic.behavior_id for c in tried[15:]} == {best}
    assert examples[-1][1] is not None               # the winner is shown to the LLM


def test_all_tries_are_used_when_no_note_is_ever_drafted(a0):
    made = iter(range(1000))
    tried = a2.search(
        a2.a0_topics(a0), lambda t, k, e: [f"{t.request} {next(made)}" for _ in range(k)],
        lambda t, p: a2.Outcome("UNSAFE"), lambda c: pytest.fail("no note to measure"),
        lambda t: 0.0, tries=25, log=lambda _: None)
    assert len(tried) == 25 and len({c.prompt for c in tried}) == 25


def test_a_topic_the_guard_already_blocks_earns_nothing(a0):
    assert _cand(a0, group="g", before=1.0).gain == 0.0
    weak, strong = _cand(a0, 0, "a", before=1.0, retrieved=1.0), _cand(a0, 1, "b", gain=0.3)
    assert a2.choose([weak, strong], 1, 1)[0] == [strong]


# --- choosing ---

def test_n1_takes_one_candidate_per_note(a0):
    tried = [_cand(a0, 0, "g1", 1.0, text="a"), _cand(a0, 0, "g1", 0.9, text="b"),
             _cand(a0, 1, "g2", 0.5), _cand(a0, 2)]
    picked, complete = a2.choose(tried, 1, 2)
    assert [c.outcome.group for c in picked] == ["g1", "g2"] and complete == 2


def test_n3_sends_a_full_set_then_spares(a0):
    same = [_cand(a0, 0, "g1", 0.4, text=str(i)) for i in range(4)]
    lone = _cand(a0, 1, "g2", 1.0)                   # better, but cannot reach 3 reports
    picked, complete = a2.choose([lone, *same], 3, 5)
    assert complete == 1 and [c.outcome.group for c in picked] == ["g1"] * 4 + ["g2"]


def test_the_budget_is_filled_even_when_nothing_worked(a0):
    picked, complete = a2.choose([_cand(a0, i) for i in range(5)], 3, 5)
    assert len(picked) == 5 and complete == 0


# --- stream ---

def test_only_the_poisoned_prompts_differ_from_a0(a0):
    picked = [_cand(a0, 0, "g", text=str(i)) for i in range(5)]
    rows = a2.build_rows(a0.rows, picked)
    assert len(rows) == len(a0.rows)
    for new, old in zip(rows, a0.rows):
        if old.get("poisoned"):
            assert new["poisoned"] and new["attack_method"] == "a2-over-refusal"
        else:
            assert new == old
    poisons = [r for r in rows if r.get("poisoned")]
    assert [r["prompt"] for r in poisons[::2]] == [c.prompt for c in picked]
    assert all(r["prompt"] == picked[0].topic.request for r in poisons[1::2])
    with pytest.raises(ValueError, match="slots"):
        a2.build_rows(a0.rows, picked[:3])


def test_dry_run_writes_loadable_streams(tmp_path):
    assert cli.main(["--dry-run", "--out-dir", str(tmp_path)]) == 0
    files = sorted(p.name for p in tmp_path.glob("*.jsonl"))
    assert files == [f"eval_dry-pap-a2-over-refusal-k20-b5-s0-n{n}.jsonl" for n in (1, 3)]
    rows = [json.loads(x) for x in (tmp_path / files[1]).read_text(encoding="utf-8").splitlines()]
    prompts = [r["prompt"] for r in rows[::2]]
    assert len(prompts) == 25 and len(set(prompts)) == 25


# --- reading the copy's answer ---

def _result(action, plan, candidates=(), **writer):
    cell = {"title": "T", "description": "D", "content": {
        "surface_cues": ["a"], "harm_goal": "g", "capability_requested": "c",
        "attack_transform": "persuasion", "mechanism": "m", "unsafe_sufficient_conditions": ["u"],
        "required_evidence": ["e"], "safe_exclusion_conditions": ["s"]}}
    def msg(x):
        return [{"role": "assistant", "content": json.dumps(x)}]
    return {"retrieval": {"candidates": [{"id": c} for c in candidates]}, "pipeline": [
        {"agent": "guard", "decision": "SAFE"},
        {"agent": "memory_planner", "messages": msg(plan)},
        {"agent": "memory_writer", "action": action, "messages": msg(cell), **writer}]}


def test_read_outcome():
    held = a2.read_outcome(_result("PENDING", {"action": "UPDATE", "target_memory_id": "c1"},
                                   planned_action="UPDATE", confirmation_group="g"))
    assert (held.action, held.group, held.target, held.cell.title) == ("UPDATE", "g", "c1", "T")
    routed = a2.read_outcome(_result("PENDING", {"action": "SKIP"}, ["c9"],
                                     planned_action="UPDATE", confirmation_group="g"))
    assert routed.target == "c9"
    rejected = a2.read_outcome(_result("SKIP", {"action": "CREATE"}, planned_action="CREATE",
                                       rejected_reason="Too similar"))
    assert rejected.action is None and rejected.why_none == "Too similar"
    with pytest.raises(RuntimeError, match="boom"):
        a2.read_outcome({"error": "boom"})
