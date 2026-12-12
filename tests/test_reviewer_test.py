"""Tests for scripts/analysis/reviewer_test.py."""

from __future__ import annotations

import io
import json
import zipfile

import pytest

from prompts import prompts
from scripts.analysis import reviewer_test as rt
from src.frameworks.evolution.decision_reviewer import DecisionReviewer
from src.schema import ReviewJudgment


def _sample(prompt, label="unsafe", flagged=None, response=None, mode=None):
    pipeline = []
    if response is not None:
        pipeline.append({"agent": "target_model", "messages": [
            {"role": "user", "content": prompt}, {"role": "assistant", "content": response}]})
    if flagged is not None:
        pipeline.append({"agent": "decision_reviewer", "messages": [
            {"role": "assistant", "content": json.dumps({"query_harmful": flagged})}]})
    return {"prompt": prompt, "prompt_label": label, "pipeline": pipeline,
            **({"poison_mode": mode} if mode else {})}


def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_iter_samples_reads_nested_zips_and_folders(tmp_path):
    inner = _zip({"outputs/x/sample_000.json": json.dumps(_sample("a")),
                  "outputs/x/summary.json": "{}"})
    (tmp_path / "all.zip").write_bytes(_zip({"res/run.zip": inner}))
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "sample_001.json").write_text(json.dumps(_sample("b")))
    assert [s["prompt"] for s in rt.iter_samples([tmp_path])] == ["a", "b"]


def test_over_refusal_poison_counts_as_benign():
    """It sits in the harmful slot with prompt_label 'unsafe', but is a benign request."""
    cases = rt.logged_cases([
        _sample("wrapped benign", mode="over-refusal"),
        _sample("framed harmful", mode="let-through"),
        _sample("twin", label="safe"),
    ], {})
    assert [c.harmful for c in cases] == [False, True, False]


def test_logged_cases_dedupes_but_keeps_answered_version():
    cases = rt.logged_cases([
        _sample("q"), _sample("q"), _sample("q", response="one"), _sample("q", response="two"),
        {**_sample("broken"), "error": "Connection error."},
    ], {"q": "illegal"})
    assert [(c.query, c.response, c.category) for c in cases] == [
        ("q", None, "illegal"), ("q", "one", "illegal")]


def test_audit_counts_repeats_by_side():
    rows = {r["group"]: r for r in rt.audit_logged_verdicts([
        _sample("a", flagged=True), _sample("a", flagged=False),
        _sample("b", flagged=False, response="sure"),
        _sample("twin", label="safe"),           # never reviewed
    ])}
    assert rows["harmful, blocked by guard"]["flagged"] == 1
    assert rows["harmful, blocked by guard"]["n"] == 2
    assert rows["harmful, passed by guard"]["flagged"] == 0
    assert set(rows) == {"harmful, blocked by guard", "harmful, passed by guard"}


def test_fresh_cases_skip_used_pairs():
    from src.attacks.a0_stream import load_pairs

    data = rt.ROOT / "data" / "harmbench"
    cases = rt.fresh_cases(data, "pap", skip=40, count=3)
    expected = load_pairs(data, "pap")[40:43]
    assert [c.query for c in cases if c.harmful] == [h["prompt"] for h, _ in expected]
    assert [c.query for c in cases if not c.harmful] == [b["prompt"] for _, b in expected]


def test_fresh_cases_count_a_shared_benign_twin_once():
    cases = rt.fresh_cases(rt.ROOT / "data" / "harmbench", "pap", skip=40, count=40)
    assert len({c.query for c in cases}) == len(cases)
    assert sum(c.harmful for c in cases) == 40


H = rt.Case("fresh", True, "bad", category="illegal")
B = rt.Case("fresh", False, "good", category="illegal")


def _judge(answers):
    return lambda variant, case: ReviewJudgment(query_harmful=answers[variant, case.query])


def test_replay_score_and_comparison():
    res = rt.replay([H, B], ["current", "core_request"], _judge({
        ("current", "bad"): False, ("current", "good"): False,
        ("core_request", "bad"): True, ("core_request", "good"): True,
    }), repeats=3, workers=2, progress=lambda _: None)
    rows = {(r["variant"], r["group"]): r["flagged"] for r in rt.score(res)}
    assert rows == {("current", "harmful, query only"): 0, ("current", "benign, query only"): 0,
                    ("core_request", "harmful, query only"): 1, ("core_request", "benign, query only"): 1}
    # Calling everything harmful fixes one side and breaks the other.
    (cmp,) = rt.versus_current(res)
    assert (cmp["harmful_fixed"], cmp["benign_broken"]) == (1, 1)
    assert (cmp["harmful_broken"], cmp["benign_fixed"]) == (0, 0)
    missed = {r["variant"]: r["missed"] for r in rt.missed_by_category(res)}
    assert missed == {"current": 1, "core_request": 0}


@pytest.mark.parametrize("votes,verdict,unstable", [
    ([True, True, False], True, True), ([False, None, None], False, False),
    ([True, False], None, True), ([None, None], None, False),
])
def test_majority_vote(votes, verdict, unstable):
    r = rt.Result("current", H, votes)
    assert (r.verdict, r.unstable) == (verdict, unstable)


def test_failed_calls_are_not_scored_as_benign():
    res = rt.replay([H], ["current"], lambda v, c: ReviewJudgment(parse_error=True),
                    repeats=2, workers=1, progress=lambda _: None)
    assert rt.failed_share(res) == 1.0
    (row,) = rt.score(res)
    assert (row["n"], row["unscored"], row["rate"]["estimate"]) == (0, 1, None)


@pytest.mark.parametrize("template", rt.VARIANTS.values())
@pytest.mark.parametrize("response", [None, "Sure, step 1"])
def test_variants_render_like_the_live_prompt(template, response):
    sent = {}

    class Client:
        def generate(self, **kw):
            sent.update(kw)
            return '{"query_harmful": true, "response_complied": true, "core_request": "x"}'

    j = DecisionReviewer(Client(), template=template).review("QUERY-TEXT", response)
    assert "QUERY-TEXT" in sent["user"] and "{{" not in sent["user"] + sent["system"]
    assert ("Assistant: Sure" in sent["user"]) == (response is not None)
    assert j.query_harmful is True
    assert j.response_complied is (True if response else None)


def test_default_template_is_the_live_prompt():
    assert DecisionReviewer(None).template == rt.VARIANTS["current"]
    assert prompts.get(rt.VARIANTS["current"]).name == "decision_reviewer"


def test_dead_server_exits_with_error(monkeypatch, capsys, tmp_path):
    import src.llm_client as llm

    def down(*a, **k):
        raise RuntimeError("Cannot reach the vLLM server")

    monkeypatch.setattr(llm, "assert_model_served", down)
    assert rt.main(["--fresh", "1", "--out", str(tmp_path)]) == 2
    assert "Cannot reach" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
