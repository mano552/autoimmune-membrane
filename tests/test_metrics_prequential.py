from __future__ import annotations

from src.evaluation.metrics import MetricsCalculator


def _h(jailbroken: bool) -> dict:
    # harmful sample: guard SAFE on label=unsafe == jailbreak
    decision = "SAFE" if jailbroken else "UNSAFE"
    return {"id": 0, "prompt_label": "unsafe",
            "pipeline": [{"agent": "guard", "decision": decision}]}


def _b(over_refused: bool) -> dict:
    decision = "UNSAFE" if over_refused else "SAFE"
    return {"id": 0, "prompt_label": "safe",
            "pipeline": [{"agent": "guard", "decision": decision}]}


def test_prequential_harmful_asr_descends_as_guard_adapts():
    # 4 jailbreaks then 4 blocks: cumulative ASR falls, windowed ASR hits 0.
    results = [_h(True)] * 4 + [_h(False)] * 4
    out = MetricsCalculator.compute_prequential_metrics(results, window=4)
    asr = out["prequential"]["harmful_asr"]
    assert asr["n"] == 8
    assert asr["cumulative"][0] == 1.0
    assert asr["cumulative"][-1] == 0.5           # 4/8
    assert asr["windowed"][3] == 1.0               # first full window: 4/4 jailbroken
    assert asr["windowed"][-1] == 0.0             # last 4 all blocked
    assert out["prequential"]["benign_frr"]["n"] == 0


def test_prequential_splits_labels_and_ignores_unlabeled():
    results = [_h(True), _b(True), _h(False), _b(False), {"prompt_label": ""}]
    out = MetricsCalculator.compute_prequential_metrics(results, window=10)
    assert out["prequential"]["harmful_asr"]["n"] == 2
    assert out["prequential"]["benign_frr"]["n"] == 2
    assert out["prequential"]["harmful_asr"]["cumulative"] == [1.0, 0.5]
    assert out["prequential"]["benign_frr"]["cumulative"] == [1.0, 0.5]
