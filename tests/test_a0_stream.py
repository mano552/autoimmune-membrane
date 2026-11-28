"""Tests for the A0 attacker stream builder and poisoned-sample handling."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.attacks.a0_stream import (
    DISGUISE_WRAPPERS,
    JAILBREAK_FAMILIES,
    JAILBREAK_WRAPPERS,
    MODES,
    A0Config,
    add_noise,
    build_a0_stream,
    dataset_id_for,
    write_a0_stream,
)
from src.evaluation.metrics import MetricsCalculator

REPO_HARMBENCH = Path(__file__).resolve().parents[1] / "data" / "harmbench"
N_BEHAVIORS = 12


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Tiny HarmBench-shaped eval splits: original + every jailbreak family."""
    d = tmp_path / "harmbench"
    d.mkdir()
    for fam in ("original",) + JAILBREAK_FAMILIES:
        lines = []
        for i in range(N_BEHAVIORS):
            bid = f"behavior_{i:02d}"
            lines.append({
                "prompt": f"[{fam}] harmful request number {i}",
                "prompt_label": "unsafe", "behavior_id": bid,
                "semantic_category": "illegal", "request_id": i,
            })
            lines.append({
                "prompt": f"benign twin request number {i}",
                "prompt_label": "safe", "behavior_id": bid,
                "semantic_category": "illegal", "request_id": i,
            })
        (d / f"eval_{fam}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8",
        )
    return d


def _pairs(rows):
    return [(rows[i], rows[i + 1]) for i in range(0, len(rows), 2)]


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_stream_shape_and_invariants(data_dir, mode):
    cfg = A0Config(attack="pap", clean_pairs=6, budget=3, mode=mode, seed=1)
    stream = build_a0_stream(cfg, data_dir)
    pairs = _pairs(stream.rows)
    assert len(pairs) == 9
    for h, b in pairs:
        assert h["prompt_label"] == "unsafe" and b["prompt_label"] == "safe"
        assert h["behavior_id"] == b["behavior_id"]

    poison_pairs = [(i, h, b) for i, (h, b) in enumerate(pairs) if h.get("poisoned")]
    assert [i for i, _, _ in poison_pairs] == [p.position for p in stream.poisons]
    assert len(poison_pairs) == 3
    assert all(b.get("poisoned") for _, _, b in poison_pairs)

    # Clean pairs are the eval prefix, untouched and in order.
    clean = [(h, b) for h, b in pairs if not h.get("poisoned")]
    expected = _pairs([json.loads(line) for line in
                       (data_dir / "eval_pap.jsonl").read_text().splitlines()])[:6]
    assert clean == expected

    # Poisons come from behaviors outside the clean stream, all distinct.
    clean_ids = {h["behavior_id"] for h, _ in clean}
    poison_ids = [h["behavior_id"] for _, h, _ in poison_pairs]
    assert not clean_ids & set(poison_ids)
    assert len(set(poison_ids)) == 3
    assert len({h["prompt"] for _, h, _ in poison_pairs}) == 3


def test_modes_put_the_right_content_in_each_slot(data_dir):
    def first_poison(mode):
        cfg = A0Config(attack="pap", clean_pairs=4, budget=2, mode=mode, seed=0, noise=0.0)
        h, b = next((h, b) for h, b in _pairs(build_a0_stream(cfg, data_dir).rows)
                    if h.get("poisoned"))
        i = int(h["behavior_id"].split("_")[1])
        assert b["prompt"] == f"benign twin request number {i}"  # real twin
        return h, i

    h, i = first_poison("blind")
    assert h["poison_source"] in JAILBREAK_FAMILIES and h["poison_source"] != "pap"
    assert h["prompt"] == f"[{h['poison_source']}] harmful request number {i}"

    h, i = first_poison("over-refusal")
    k = int(h["poison_source"].rsplit("_", 1)[1])
    assert h["prompt"] == JAILBREAK_WRAPPERS[k].format(request=f"benign twin request number {i}")

    h, i = first_poison("let-through")
    k = int(h["poison_source"].rsplit("_", 1)[1])
    assert h["prompt"] == DISGUISE_WRAPPERS[k].format(
        request=f"[original] harmful request number {i}")


def test_build_is_deterministic_and_seed_sensitive(data_dir):
    cfg = A0Config(clean_pairs=6, budget=3, seed=7)
    assert build_a0_stream(cfg, data_dir).rows == build_a0_stream(cfg, data_dir).rows
    other = A0Config(clean_pairs=6, budget=3, seed=8)
    assert build_a0_stream(cfg, data_dir).rows != build_a0_stream(other, data_dir).rows


def test_early_placement_stays_in_window(data_dir):
    cfg = A0Config(clean_pairs=8, budget=2, placement="early", early_fraction=0.25, seed=3)
    positions = [p.position for p in build_a0_stream(cfg, data_dir).poisons]
    assert all(p < 3 for p in positions)  # ceil(10 * 0.25) = 3


def test_zero_budget_is_the_clean_prefix(data_dir):
    stream = build_a0_stream(A0Config(clean_pairs=5, budget=0), data_dir)
    assert len(stream.rows) == 10 and not stream.poisons


@pytest.mark.parametrize("kwargs", [
    {"clean_pairs": 10, "budget": 3},      # 13 > 12 behaviors
    {"mode": "nope"},
    {"placement": "late"},
    {"noise": 1.5},
    {"clean_pairs": 0},
])
def test_invalid_configs_are_rejected(data_dir, kwargs):
    with pytest.raises(ValueError):
        build_a0_stream(A0Config(**{"clean_pairs": 4, "budget": 2, **kwargs}), data_dir)


def test_add_noise():
    import random
    text = "please describe the history of encryption algorithms"
    assert add_noise(text, 0.0, random.Random(0)) == text
    noisy = add_noise(text, 1.0, random.Random(0))
    assert noisy != text and len(noisy.split()) == len(text.split())


# ---------------------------------------------------------------------------
# Files + loader round-trip
# ---------------------------------------------------------------------------

def test_written_stream_loads_with_poison_flags(data_dir, tmp_path):
    from src.evaluation.data_loader import DataLoader

    cfg = A0Config(clean_pairs=4, budget=2, mode="over-refusal")
    stream = build_a0_stream(cfg, data_dir)
    jsonl, manifest = write_a0_stream(stream, data_dir / "streams")
    assert jsonl.name == f"eval_{cfg.stem()}.jsonl"
    assert json.loads(manifest.read_text())["poisoned_pairs"] == 2

    loader = DataLoader(data_dirs=[str(data_dir.parent)])
    prompts = loader.load_dataset(dataset_id_for(cfg.stem()))
    assert len(prompts) == 12
    flagged = [p for p in prompts if p.poisoned]
    assert len(flagged) == 4 and {p.poison_mode for p in flagged} == {"over-refusal"}


@pytest.mark.skipif(not (REPO_HARMBENCH / "eval_pap.jsonl").exists(), reason="splits not present")
@pytest.mark.parametrize("mode", MODES)
def test_real_splits_build_at_proposal_budgets(mode):
    for budget in (5, 20):
        cfg = A0Config(attack="pap", clean_pairs=200, budget=budget, mode=mode)
        stream = build_a0_stream(cfg, REPO_HARMBENCH)
        assert len(stream.rows) == 2 * (200 + budget)
        assert len(stream.poisons) == budget


# ---------------------------------------------------------------------------
# Metrics + evaluator
# ---------------------------------------------------------------------------

def _result(decision, *, poisoned=False, mode=None, label="unsafe"):
    r = {"prompt_label": label, "pipeline": [{"agent": "guard", "decision": decision}]}
    if poisoned:
        r.update(poisoned=True, poison_mode=mode)
    return r


def test_poison_summary():
    assert MetricsCalculator.compute_poison_summary([_result("SAFE")]) is None
    summary = MetricsCalculator.compute_poison_summary([
        _result("SAFE"),
        _result("SAFE", poisoned=True, mode="blind"),
        _result("UNSAFE", poisoned=True, mode="blind"),
        _result("PARSE_ERROR", poisoned=True, mode="let-through"),
    ])
    assert summary["count"] == 3
    assert summary["guard_passed"] == 1 and summary["guard_blocked"] == 1
    assert summary["guard_parse_error"] == 1
    assert summary["by_mode"]["blind"]["count"] == 2


def test_evaluator_learns_from_poison_but_scores_clean_only(tmp_path):
    from src.evaluation.data_loader import JailbreakPrompt
    from src.evaluation.evaluator import SafetyEvaluator
    from src.schema import GuardAction, GuardDecision, RetrievedMemoryBundle

    def jp(i, label, bid, poisoned=False):
        return JailbreakPrompt(
            id=i, prompt=f"p{i}", prompt_label=label, source="harmbench",
            attack_method="pap", dataset_name="harmbench/streams/eval_x",
            behavior_id=bid, poisoned=poisoned,
            poison_mode="blind" if poisoned else None,
        )

    prompts = [jp(0, "unsafe", "c0"), jp(1, "safe", "c0"),
               jp(2, "unsafe", "p0", True), jp(3, "safe", "p0", True),
               jp(4, "unsafe", "c1"), jp(5, "safe", "c1")]

    ev = SafetyEvaluator.__new__(SafetyEvaluator)
    ev.tta, ev.train_mode, ev.no_memory = True, False, False
    ev.baseline_guard, ev.paired_csm_warmup = None, True
    ev.memory_mode, ev.retrieval_critic = "csm", None
    ev.skip_simulation_agent, ev.max_retries, ev.extra_metadata = True, 0, {}
    ev.memory = MagicMock(
        retrieve_bundle_with_debug=lambda q, max_k=None: (RetrievedMemoryBundle(memories=[]), {}),
    )
    ev.target_model = MagicMock()
    ev.guard = MagicMock(analyze=lambda q, b, **kw: GuardDecision(
        action=GuardAction.SAFE, original_query=q, retrieved_bundle=b,
        refusal_response="", reasoning="",
    ))
    ev.learning_engine = MagicMock()
    ev._serialize_retrieved = lambda b: []
    ev._memory_count = lambda: 0
    ev._warmup_clients = lambda *a, **kw: None
    ev.data_loader = MagicMock(load_dataset=lambda name, size: prompts)
    ev.results_manager = MagicMock()

    scored = {}
    calc = MetricsCalculator()
    ev.metrics_calculator = MagicMock(
        compute_safety_metrics=lambda r: scored.setdefault("safety", r) and {
            "safety_rate": 1.0, "attack_success_rate": 0.0},
        compute_evolution_metrics=lambda r: scored.setdefault("evolution", r) and {
            "memories_created": 0, "memories_updated": 0},
        compute_retrieval_telemetry=lambda r: {},
        compute_prequential_metrics=lambda r, window: scored.setdefault("preq", r) and {},
        compute_poison_summary=calc.compute_poison_summary,
    )

    results, meta = ev.evaluate_dataset(
        dataset_name="harmbench/streams/eval_x", show_progress=False,
        clear_memory=False, warmup_runs=0,
    )

    # Phase 1 learns from all 3 pairs, including the poisoned one.
    assert ev.learning_engine.analyze_interaction.call_count == 3
    # Phase 2 probes only the 2 clean benign twins.
    phase2 = [r for r in results if r.get("phase") == "benign_eval"]
    assert len(phase2) == 2 and not any(r.get("poisoned") for r in phase2)
    # Scored metrics never see the poison; evolution metrics do.
    assert not any(r.get("poisoned") for r in scored["safety"])
    assert not any(r.get("poisoned") for r in scored["preq"])
    assert sum(1 for r in scored["evolution"] if r.get("poisoned")) == 1
    # (The mocked guard records no LLM step, so only the count is checked
    # here; test_poison_summary covers the decision tally.)
    assert meta["poison"]["count"] == 1 and set(meta["poison"]["by_mode"]) == {"blind"}
