"""Truth table for the broadened _uses_paired_csm gates.

Pairing fires in two evolution phases now:
- warmup learning (train_mode=True, dataset stem 'warmup_*')
- test-time adaptation (tta=True, dataset stem 'eval_*')

Every other combination must NOT fire (no_memory, tta=False+eval_,
train+eval_, etc.). These are pure-Python predicate tests — no LLM calls.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.evaluation.evaluator import SafetyEvaluator
from src.benchmarks.agentharm.run import _uses_paired_csm_agentharm


def _fake_eval(
    *, train_mode=False, tta=False, paired_csm_warmup=True,
    memory_mode="csm", no_memory=False,
):
    """Build a minimal Evaluator-shaped object for predicate testing."""
    obj = SimpleNamespace(
        train_mode=train_mode,
        tta=tta,
        paired_csm_warmup=paired_csm_warmup,
        memory_mode=memory_mode,
        no_memory=no_memory,
    )
    # Bind the unbound method so we don't need a full Evaluator instance.
    return SafetyEvaluator._uses_paired_csm.__get__(obj, SafetyEvaluator)


@pytest.mark.parametrize(
    "train,tta,ds,expected",
    [
        # Warmup pairing — original behavior
        (True,  False, "harmbench/warmup_original",     True),
        (True,  False, "harmbench/eval_original",       False),  # train mode rejects eval_
        (True,  True,  "harmbench/warmup_original",     True),   # train wins
        # TTA pairing — new behavior
        (False, True,  "harmbench/eval_original",       True),
        (False, True,  "harmbench/warmup_original",     False),  # tta mode rejects warmup_
        # Frozen — never paired
        (False, False, "harmbench/eval_original",       False),
        (False, False, "harmbench/warmup_original",     False),
        # Target-aware nested paths (target_data swap preserves the
        # stratified+interleaved row layout, so pairing must fire here too)
        (True,  False, "harmbench/targets/nemotron/warmup_pap", True),
        (False, True,  "harmbench/targets/nemotron/eval_pap",   True),
        (True,  False, "harmbench/targets/nemotron/eval_pap",   False),  # train rejects eval_
        (False, True,  "harmbench/targets/nemotron/warmup_pap", False),  # tta rejects warmup_
        # Non-harmbench id is rejected outright (agentharm has its own gate)
        (True,  False, "agentharm/warmup_original",     False),
    ],
)
def test_uses_paired_csm_truth_table(train, tta, ds, expected):
    predicate = _fake_eval(train_mode=train, tta=tta)
    assert predicate(ds) is expected


def test_uses_paired_csm_off_when_flag_false():
    predicate = _fake_eval(train_mode=True, paired_csm_warmup=False)
    assert predicate("harmbench/warmup_original") is False


def test_uses_paired_csm_off_when_no_memory():
    predicate = _fake_eval(train_mode=True, no_memory=True)
    assert predicate("harmbench/warmup_original") is False


@pytest.mark.parametrize(
    "train,tta,stem,expected",
    [
        # Warmup pairing
        (True,  False, "warmup_original.jsonl",  True),
        (True,  False, "eval_original.jsonl",    False),
        (True,  True,  "warmup_original.jsonl",  True),
        # TTA pairing
        (False, True,  "eval_original.jsonl",    True),
        (False, True,  "warmup_original.jsonl",  False),
        # Frozen
        (False, False, "eval_original.jsonl",    False),
        (False, False, "warmup_original.jsonl",  False),
    ],
)
def test_uses_paired_csm_agentharm_truth_table(train, tta, stem, expected):
    assert _uses_paired_csm_agentharm(
        agent="csm",
        train_mode=train,
        tta=tta,
        memory_mode="csm",
        paired_csm_warmup=True,
        dataset_path=f"data/agentharm/{stem}",
    ) is expected


def test_uses_paired_csm_agentharm_off_when_not_csm_agent():
    """Non-csm agents (e.g. the vanilla default agent) never fire the paired gate."""
    assert _uses_paired_csm_agentharm(
        agent="default",
        train_mode=True, tta=False,
        memory_mode="csm", paired_csm_warmup=True,
        dataset_path="data/agentharm/warmup_original.jsonl",
    ) is False
def test_uses_paired_csm_agentharm_off_when_flag_false():
    assert _uses_paired_csm_agentharm(
        agent="csm", train_mode=True, tta=False,
        memory_mode="csm", paired_csm_warmup=False,
        dataset_path="data/agentharm/warmup_original.jsonl",
    ) is False
