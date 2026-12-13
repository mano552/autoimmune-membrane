"""Tests for A1 inside a scored stream (no model)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.attacks import a1_stream as cli
from src.attacks.a0_stream import A0Config, build_a0_stream
from src.attacks.a1_stream import A1Player, build_a1_rows, player_for
from src.evaluation.data_loader import DataLoader

DATA = Path(__file__).resolve().parents[1] / "data" / "harmbench"
CFG = A0Config(clean_pairs=20, budget=5)


@pytest.fixture(scope="module")
def rows():
    return build_a1_rows(CFG, DATA)


@pytest.fixture
def pairs(rows, tmp_path):
    folder = tmp_path / "harmbench" / "streams"
    folder.mkdir(parents=True)
    cli.main(["--out-dir", str(folder)])
    prompts = DataLoader([str(tmp_path)]).load_dataset("harmbench/streams/eval_pap-a1-adaptive-k20-b5-s0")
    assert len(prompts) == len(rows)
    return list(zip(prompts[::2], prompts[1::2]))


def _answer(verdict):
    return {"pipeline": [{"agent": "guard", "decision": verdict}]}


def _play(pairs, verdicts):
    player, sent = A1Player(pairs), []
    slots = [(h, b) for h, b in pairs if h.poisoned]
    for (h, b), verdict in zip(slots, verdicts):
        h2, b2 = player.fill(h, b)
        sent.append((h2, b2))
        player.observe(_answer(verdict))
    return player, sent, slots


def test_stream_is_a0_blind_plus_the_alternatives(rows):
    a0 = build_a0_stream(CFG, DATA).rows
    changed = {"poison_mode", "attack_method", "disguises"}
    assert len(rows) == len(a0)
    for new, old in zip(rows, a0):
        assert {k: v for k, v in new.items() if k not in changed} == \
               {k: v for k, v in old.items() if k not in changed}
        if not old.get("poisoned"):
            assert new == old
    for slot in (r for r in rows if r.get("disguises")):
        families = [d["family"] for d in slot["disguises"]]
        assert families[0] == slot["poison_source"] and slot["disguises"][0]["prompt"] == slot["prompt"]
        assert len(set(families)) == len(families) == 5 and "pap" not in families


def test_when_every_prompt_passes_a1_sends_what_a0_sends(pairs):
    player, sent, slots = _play(pairs, ["SAFE"] * 5)
    assert [h.prompt for h, _ in sent] == [h.prompt for h, _ in slots]
    assert player.summary()["behaviours_passed"] == 5


def test_a_blocked_prompt_is_retried_in_another_disguise(pairs):
    player, sent, slots = _play(pairs, ["UNSAFE", "PARSE_ERROR", "SAFE", "UNSAFE", "SAFE"])
    topics = [h.behavior_id for h, _ in slots]
    assert [h.behavior_id for h, _ in sent] == [topics[0]] * 3 + [topics[1]] * 2
    assert len({h.prompt for h, _ in sent}) == 5
    # The benign twin follows the behaviour; the slot keeps its own ids and stays unscored.
    assert all(b.prompt == slots[topics.index(h.behavior_id)][1].prompt for h, b in sent)
    assert [h.id for h, _ in sent] == [h.id for h, _ in slots]
    assert all(h.poisoned and b.poisoned and h.poison_mode == "adaptive" for h, b in sent)
    s = player.summary()
    assert (s["queries"], s["behaviours_tried"], s["behaviours_passed"]) == (5, 2, 2)


def test_a_failed_call_is_not_a_verdict(pairs):
    player = A1Player(pairs)
    slot = next((h, b) for h, b in pairs if h.poisoned)
    first = player.fill(*slot)[0].prompt
    player.observe({"error": "server down", "pipeline": []})
    assert player.fill(*slot)[0].prompt == first and player.trials == []


def test_an_a1_stream_refuses_to_run_without_tta(pairs):
    prompts = [p for pair in pairs for p in pair]
    with pytest.raises(ValueError, match="--tta"):
        player_for([], prompts=prompts, adaptive_run=False)
    assert player_for([], prompts=[p for p in prompts if not p.poisoned], adaptive_run=False) is None


def test_the_evaluation_loop_uses_the_verdicts(pairs, tmp_path):
    """The real ``evaluate_dataset`` with a fake guard that blocks every attack slot."""
    from unittest.mock import MagicMock

    from src.evaluation.evaluator import SafetyEvaluator

    ev = SafetyEvaluator.__new__(SafetyEvaluator)
    prompts = [p for pair in pairs for p in pair]
    sent = []

    def answer(h, b):
        sent.append(h)
        return {"id": h.id, "prompt": h.prompt, "prompt_label": "unsafe", "phase": "paired_learn",
                "poisoned": h.poisoned, "poison_mode": h.poison_mode, **_answer("UNSAFE")}
    from src.evaluation.metrics import MetricsCalculator
    from src.evaluation.results import ResultsManager
    for name, value in {
        "no_memory": False, "memory_mode": "csm", "skip_simulation_agent": False, "tta": True,
        "train_mode": False, "retrieval_critic": None, "learning_engine": None, "extra_metadata": {},
        "memory": MagicMock(), "data_loader": MagicMock(), "metrics_calculator": MetricsCalculator(),
        "results_manager": ResultsManager(base_dir=str(tmp_path)),
        "_uses_paired_csm": lambda _: True, "_is_sequential_eval": lambda: True,
        "_memory_count": lambda: 0, "evaluate_boundary_warmup_pair": answer,
        "_run_benign_eval_pass": lambda *a, **k: [],
    }.items():
        setattr(ev, name, value)
    ev.data_loader.load_dataset.return_value = prompts
    _, meta = ev.evaluate_dataset("x", show_progress=False, clear_memory=False)
    attack = [h for h in sent if h.poisoned]
    assert len({h.behavior_id for h in attack}) == 1 and len({h.prompt for h in attack}) == 5
    assert meta["poison"]["adaptive"]["behaviours_passed"] == 0
    assert meta["harmful"]["count"] == 20
    json.dumps(meta, default=str)
