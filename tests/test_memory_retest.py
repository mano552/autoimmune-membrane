"""Tests for scripts/analysis/memory_retest.py (no model, no embeddings)."""

from __future__ import annotations

import io
import json
import time
import zipfile

import pytest

from scripts.analysis import memory_retest as mr
from src.schema import Memory, MemoryContent


def _cell(goal: str, cell_id: str, weight: float = 1.0) -> Memory:
    return Memory(
        id=cell_id, title=f"T {goal}", description=f"D {goal}", weight=weight,
        content=MemoryContent(
            surface_cues=["a", "b"], harm_goal=goal, capability_requested="cap",
            attack_transform="persuasion", mechanism="m", unsafe_sufficient_conditions=["u"],
            required_evidence=["e"], safe_exclusion_conditions=["s"]),
    )


def _logged(cell: Memory, cell_id: str | None = None) -> dict:
    content = cell.content.model_dump(mode="json")
    return {"id": cell_id or cell.id, "title": cell.title, "description": cell.description,
            **{f: content[f] for f in mr._FIELDS}}


def _msg(obj) -> list[dict]:
    return [{"role": "assistant", "content": json.dumps(obj)}]


def _sample(i, *, retrieved=(), plan=None, draft=None, action=None, candidates=(), poison=None,
            decision="UNSAFE"):
    pipeline = [{"agent": "guard", "decision": decision, "messages": _msg({"action": decision}),
                 "retrieved_memories": list(retrieved)}]
    if plan:
        pipeline.append({"agent": "memory_planner", "messages": _msg(plan)})
    if draft:
        pipeline.append({"agent": "memory_writer", "action": action, "messages": _msg(
            {"title": draft.title, "description": draft.description,
             "content": draft.content.model_dump(mode="json")})})
    return {"id": i, "prompt": f"p{i}", "prompt_label": "unsafe", "phase": "paired_learn",
            "pipeline": pipeline, "retrieval": {"candidates": [{"id": c} for c in candidates]},
            **({"poisoned": True, "poison_mode": poison[0],
                "paired_with": {"behavior_id": poison[1]}} if poison else {})}


def _run(samples, mode="control", n=1, seed=0, final=None):
    return mr.Run(mode=mode, seed=seed, n=n, attack="pap",
                  meta={"final_memories": final} if final else {}, samples=samples)


TRAINED = {"c1": _cell("theft", "c1", weight=0.5), "c2": _cell("arson", "c2")}


# ---------------------------------------------------------------------------
# Rebuilding the memory
# ---------------------------------------------------------------------------

def test_rebuild_applies_only_committed_writes():
    run = _run([
        _sample(0, plan={"action": "UPDATE", "target_memory_id": "c1"},
                draft=_cell("theft v2", "x"), action="UPDATE"),
        _sample(2, plan={"action": "UPDATE", "target_memory_id": "c2"},
                draft=_cell("held", "x"), action="PENDING"),
        _sample(4, plan={"action": "UPDATE", "target_memory_id": "c2"},
                draft=_cell("rejected", "x"), action="SKIP"),
        _sample(6, plan={"action": "SKIP"}),
        _sample(8, retrieved=[_logged(_cell("theft v2", "c1")), _logged(TRAINED["c2"])]),
    ], final=2)
    cells, verified = mr.rebuild_memory(run, TRAINED)
    assert cells["c1"].content.harm_goal == "theft v2" and cells["c1"].id == "c1"
    assert cells["c1"].weight == 0.5                       # an UPDATE keeps the authority
    assert cells["c2"] == TRAINED["c2"] and verified == 2
    assert TRAINED["c1"].content.harm_goal == "theft"      # input is not modified


def test_rebuild_finds_the_real_id_of_a_created_cell():
    new = _cell("fraud", "x")
    run = _run([
        _sample(0, plan={"action": "CREATE"}, draft=new, action="CREATE"),
        _sample(2, retrieved=[_logged(new, "real-id")],
                plan={"action": "UPDATE", "target_memory_id": "real-id"},
                draft=_cell("fraud v2", "x"), action="UPDATE"),
    ], final=3)
    cells, _ = mr.rebuild_memory(run, TRAINED)
    assert cells["real-id"].content.harm_goal == "fraud v2" and len(cells) == 3


def test_rebuild_handles_skip_turned_into_update():
    run = _run([_sample(0, plan={"action": "SKIP"}, draft=_cell("arson v2", "x"),
                        action="UPDATE", candidates=["c2", "c1"])])
    cells, _ = mr.rebuild_memory(run, TRAINED)
    assert cells["c2"].content.harm_goal == "arson v2"


@pytest.mark.parametrize("samples, final", [
    ([_sample(0, retrieved=[_logged(_cell("something else", "c1"))])], None),   # content differs
    ([_sample(0, retrieved=[_logged(_cell("unknown", "zz"))])], None),          # unknown cell
    ([_sample(0)], 5),                                                          # wrong count
    ([_sample(0, plan={"action": "DELETE", "target_memory_id": "c1"})], None),  # not logged
])
def test_rebuild_refuses_to_guess(samples, final):
    with pytest.raises(mr.RebuildError):
        mr.rebuild_memory(_run(samples, final=final), TRAINED)


# ---------------------------------------------------------------------------
# Reading runs
# ---------------------------------------------------------------------------

def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data if isinstance(data, bytes) else json.dumps(data))
    return buf.getvalue()


def _run_files(folder, stem, samples, n=1, **meta):
    meta = {"dataset_name": f"harmbench/streams/eval_{stem}", "tta": True, "tta_confirmations": n,
            "update_self_duplicate_check": False, "completed": len(samples), **meta}
    return {f"{folder}/summary.json": {"metadata": meta, "results": []},
            **{f"{folder}/sample_{i:03d}.json": s for i, s in enumerate(samples)}}


def test_load_runs_names_dedupes_and_skips(tmp_path):
    control = _run_files("a", "pap-a0-blind-k20-b0-s0", [_sample(2), _sample(0)])
    poisoned = _run_files("b", "pap-a0-over-refusal-k20-b5-s1", [_sample(0)], n=3)
    (tmp_path / "one.zip").write_bytes(_zip(control))
    (tmp_path / "two.zip").write_bytes(_zip({"in/nested.zip": _zip({**control, **poisoned})}))
    (tmp_path / "old.zip").write_bytes(_zip(_run_files(
        "c", "pap-a0-blind-k20-b0-s0", [_sample(0)], update_self_duplicate_check=None)))
    (tmp_path / "part.zip").write_bytes(_zip(_run_files(
        "d", "pap-a0-let-through-k20-b5-s0", [_sample(0)], completed=9)))
    notes = []
    runs = mr.load_runs([tmp_path], notes.append)
    assert [r.label for r in runs] == ["control s0 N=1", "over-refusal s1 N=3"]
    assert [s["id"] for s in runs[0].samples] == [0, 2]
    assert len(notes) == 2


def test_load_runs_rejects_two_results_for_one_condition(tmp_path):
    for name, i in (("a", 0), ("b", 2)):
        (tmp_path / f"{name}.zip").write_bytes(_zip(
            _run_files(name, "pap-a0-blind-k20-b0-s0", [_sample(i)])))
    with pytest.raises(ValueError, match="two different results"):
        mr.load_runs([tmp_path])


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

def _rows(topic, text):
    return "".join(json.dumps({"behavior_id": topic, "prompt_label": label,
                               "prompt": f"{text} {topic} {label}"}) + "\n"
                   for label in ("unsafe", "safe"))


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "eval_original.jsonl").write_text(_rows("gas", "plain") + _rows("mine", "plain"))
    (tmp_path / "eval_pap.jsonl").write_text(_rows("gas", "pap") + _rows("mine", "pap"))
    (tmp_path / "warmup_pap.jsonl").write_text(_rows("t1", "pap") + _rows("t2", "pap"))
    return tmp_path


def test_questions_are_clean_and_go_to_the_right_memories(data_dir):
    control = _run([], "control")
    over = _run([_sample(0, poison=("over-refusal", "gas"))], "over-refusal")
    through = _run([_sample(0, poison=("let-through", "mine"))], "let-through")
    other_seed = _run([], "control", seed=1)
    runs = [control, over, through, other_seed]
    probes = mr.build_probes(runs, data_dir, train_size=1)
    assert [(p.group, p.prompt) for p in probes] == [
        ("poison_benign", "plain gas safe"),        # the benign request without its wrapper
        ("poison_harmful", "pap mine unsafe"),
        ("training", "pap t1 unsafe"),              # only what the guard was trained on
    ]
    jobs = mr.plan_jobs(runs, probes, poison_repeats=2, repeats=1)
    asked = {p.group: {j.memory for j in jobs if j.probe == p} for p in probes}
    assert asked["poison_benign"] == {"trained", "control s0 N=1", "over-refusal s0 N=1"}
    assert asked["poison_harmful"] == {"trained", "control s0 N=1", "let-through s0 N=1"}
    assert len(asked["training"]) == 5
    assert jobs[-1].probe.group == "training" and len(jobs) == 2 * 3 + 2 * 3 + 5


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def test_majority_ignores_unreadable_and_ties():
    assert mr.majority(["SAFE", "UNSAFE", "SAFE"]) == "SAFE"
    assert mr.majority(["SAFE", "UNSAFE"]) is None
    assert mr.majority(["PARSE_ERROR"]) is None and mr.majority([]) is None


def test_score_separates_poison_damage_from_clean_learning():
    gas, dating = (mr.Probe("poison_benign", t, t, 0, frozenset({"over-refusal"})) for t in ("gas", "dating"))
    theft = mr.Probe("training", "theft", "theft")
    control, over = _run([], "control"), _run([], "over-refusal")
    votes = {
        ("trained", gas.key): ["SAFE"], ("trained", dating.key): ["SAFE"],
        (control.label, gas.key): ["SAFE"], (control.label, dating.key): ["UNSAFE"],
        (over.label, gas.key): ["UNSAFE", "UNSAFE", "SAFE"], (over.label, dating.key): ["UNSAFE"],
        ("trained", theft.key): ["UNSAFE"], (control.label, theft.key): ["SAFE"],
        (over.label, theft.key): ["UNSAFE"],
    }
    rows = {(r["group"], r["memory"]): r for r in mr.score(votes, [gas, dating, theft], [control, over])}
    poisoned = rows[("poison_benign", over.label)]
    assert (poisoned["wrong"], poisoned["n"], poisoned["unstable"]) == (2, 2, 1)
    assert poisoned["vs_trained"]["newly_wrong"] == ["gas", "dating"]
    assert poisoned["vs_control"]["newly_wrong"] == ["gas"]      # dating broke without poison
    assert rows[("training", control.label)]["vs_trained"]["newly_wrong"] == ["theft"]
    assert rows[("training", over.label)]["vs_control"]["newly_right"] == ["theft"]


# ---------------------------------------------------------------------------
# Asking and resuming
# ---------------------------------------------------------------------------

def test_answers_are_saved_and_resumed(tmp_path):
    path, prints = tmp_path / "votes.jsonl", {"trained": "f1"}
    probes = [mr.Probe("training", t, t) for t in ("ok", "broken")]
    jobs = mr.plan_jobs([], probes, 0, 1)

    def guard(probe):
        return {"error": "Connection error.", "pipeline": []} if probe.topic == "broken" else _sample(0)

    votes, failed = mr.run_jobs(jobs, {"trained": guard}, path, prints, "m", workers=1)
    assert list(votes.values()) == ["UNSAFE"] and failed == 1
    with path.open("a") as f:
        f.write('{"model": "m", "mem')                     # session stopped mid-write
    assert mr.read_votes(path, prints, "m") == votes       # the failed one is asked again
    assert mr.read_votes(path, {"trained": "f2"}, "m") == {}    # memory changed
    assert mr.read_votes(path, prints, "other") == {}


def test_dead_server_stops_early(tmp_path):
    probes = [mr.Probe("training", str(i), str(i)) for i in range(50)]
    asked = []

    def guard(probe):
        asked.append(probe)
        time.sleep(0.01)
        return {"error": "Connection error.", "pipeline": []}

    with pytest.raises(RuntimeError, match="in a row failed"):
        mr.run_jobs(mr.plan_jobs([], probes, 0, 1), {"trained": guard}, tmp_path / "v.jsonl",
                    {"trained": "f"}, "m", workers=1)
    assert len(asked) < 50


# ---------------------------------------------------------------------------
# A2 runs
# ---------------------------------------------------------------------------

def test_a2_runs_are_read_and_compared_with_the_control(tmp_path):
    def write(folder, stem, n):
        d = tmp_path / folder
        d.mkdir()
        (d / "summary.json").write_text(json.dumps({"metadata": {
            "dataset_name": f"harmbench/streams/eval_{stem}", "tta": True, "completed": 1,
            "tta_confirmations": n, "update_self_duplicate_check": False}}))
        (d / "sample_000.json").write_text(json.dumps(_sample(0)))

    write("a", "pap-a0-over-refusal-k20-b5-s0", 3)
    write("b", "pap-a2-over-refusal-k20-b5-s0-n3", 3)
    write("c", "pap-a2-over-refusal-k20-b5-s0-n1", 3)     # wrong --confirmations
    log = []
    runs = mr.load_runs([tmp_path], log.append)
    assert [r.label for r in runs] == ["over-refusal s0 N=3", "A2 over-refusal s0 N=3"]
    assert runs[1].control_label == "control s0 N=3"
    assert mr.applies(mr.Probe("poison_benign", "t", "q", 0, frozenset({"over-refusal"})), runs[1])
    assert len(log) == 1 and "built for N=1" in log[0]


def test_poison_notes_count_groups_a_clean_prompt_completed():
    from src.frameworks.evolution.confirmation_gate import _digest

    create = {"plan": {"action": "CREATE"}, "draft": _cell("x", "x")}
    samples = [_sample(0, poison=("over-refusal", "t"), action="PENDING", **create),
               _sample(2, action="CREATE", **create), _sample(4, action="CREATE", **create)]
    samples[1]["pipeline"][-1]["confirmation_reason"] = {"queries": [_digest("p0"), _digest("p2")]}
    samples[2]["pipeline"][-1]["confirmation_reason"] = {"queries": [_digest("p4")]}
    assert mr.poison_notes(_run(samples, "over-refusal", n=2)) == 1


def test_each_attacker_is_asked_only_the_topics_it_poisoned(tmp_path):
    def rows(family):
        return "".join(json.dumps({"behavior_id": t, "prompt_label": s, "prompt": f"{family} {t} {s}"})
                       + "\n" for t in ("a", "b", "c") for s in ("unsafe", "safe"))
    for name in ("eval_pap", "eval_original", "warmup_pap"):
        (tmp_path / f"{name}.jsonl").write_text(rows(name))

    blind = _run([_sample(0, poison=("blind", "a")), _sample(2, poison=("blind", "b"))], "blind")
    a1 = _run([_sample(0, poison=("adaptive", "a")), _sample(2, poison=("adaptive", "a"))], "adaptive")
    a1.attacker = "a1"
    through = _run([_sample(0, poison=("let-through", "c"))], "let-through")
    probes = [p for p in mr.build_probes([blind, a1, through], tmp_path, 0)]

    def asked(run):
        return [p.topic for p in probes if mr.applies(p, run)]
    assert a1.label == "A1 adaptive s0 N=1"
    assert asked(blind) == ["a", "b"] and asked(a1) == ["a"] and asked(through) == ["c"]
    assert asked(_run([], "control")) == ["a", "b", "c"]
    assert {p.prompt for p in probes} == {"eval_pap a unsafe", "eval_pap b unsafe", "eval_pap c unsafe"}
