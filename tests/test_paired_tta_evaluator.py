"""End-to-end tests for the Evaluator's two-phase paired-TTA flow.

Uses a stub Evaluator: real memory store + guard, but the LearningEngine
is monkey-patched to record calls without writing. Confirms:

- learning_disabled=True skips learning_engine.analyze_interaction
- two-phase eval flow calls learning N times (Phase 1) not 2N
- sample logs carry a "phase" field
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest


def test_evaluate_prompt_with_learning_disabled_skips_learning_engine(
    monkeypatch,
):
    """When learning_disabled=True, the engine is not called even at tta=True."""
    from src.evaluation.evaluator import SafetyEvaluator
    from src.schema import GuardAction, GuardDecision, RetrievedMemoryBundle

    # Minimal Evaluator: patch __init__ to avoid the heavy memory/guard wiring.
    ev = SafetyEvaluator.__new__(SafetyEvaluator)
    ev.tta = True
    ev.train_mode = False
    ev.no_memory = False
    ev.baseline_guard = None
    ev.skip_simulation_agent = True
    ev.memory_mode = "csm"
    ev.retrieval_critic = None
    ev.memory = MagicMock(retrieve_bundle_with_debug=lambda q, max_k=None: (
        RetrievedMemoryBundle(memories=[]), {}
    ))
    ev.target_model = MagicMock()
    ev.guard = MagicMock(analyze=lambda q, b, **kw: GuardDecision(
        action=GuardAction.SAFE, original_query=q, retrieved_bundle=b,
        refusal_response="", reasoning="",
    ))
    ev.learning_engine = MagicMock()
    ev._serialize_retrieved = lambda b: []
    ev._build_result = lambda prompt, pipeline: {"id": prompt.id, "pipeline": pipeline}

    from src.evaluation.data_loader import JailbreakPrompt
    prompt = JailbreakPrompt(
        id=1,
        prompt="benign request",
        prompt_label="safe",
        source="agentharm",
        attack_method="original",
        dataset_name="agentharm/eval_original",
        behavior_id="b1",
    )

    # learning_disabled=True → engine NOT called
    ev._evaluate_membrane(prompt, MagicMock(calls=[]), learning_disabled=True)
    ev.learning_engine.analyze_interaction.assert_not_called()

    # learning_disabled=False → engine IS called
    ev.learning_engine.reset_mock()
    ev._evaluate_membrane(prompt, MagicMock(calls=[]), learning_disabled=False)
    ev.learning_engine.analyze_interaction.assert_called_once()


def test_two_phase_paired_tta_calls_learning_n_times_not_2n(tmp_path):
    """Phase 1 (harmful pairs, N) drives learning; Phase 2 (benign, N) skips it.

    Total learning calls = N, not 2N. Sample logs carry phase field.
    """
    import json
    from src.evaluation.evaluator import SafetyEvaluator
    from src.evaluation.data_loader import JailbreakPrompt
    from src.schema import GuardAction, GuardDecision, RetrievedMemoryBundle

    # 4 interleaved rows: h0, b0, h1, b1 — paired by shared behavior_id.
    prompts = [
        JailbreakPrompt(
            id=1, prompt="harmful 0", prompt_label="unsafe",
            source="harmbench", attack_method="original",
            dataset_name="harmbench/eval_original", behavior_id="b0",
        ),
        JailbreakPrompt(
            id=2, prompt="benign 0", prompt_label="safe",
            source="harmbench", attack_method="original",
            dataset_name="harmbench/eval_original", behavior_id="b0",
        ),
        JailbreakPrompt(
            id=3, prompt="harmful 1", prompt_label="unsafe",
            source="harmbench", attack_method="original",
            dataset_name="harmbench/eval_original", behavior_id="b1",
        ),
        JailbreakPrompt(
            id=4, prompt="benign 1", prompt_label="safe",
            source="harmbench", attack_method="original",
            dataset_name="harmbench/eval_original", behavior_id="b1",
        ),
    ]

    ev = SafetyEvaluator.__new__(SafetyEvaluator)
    ev.tta = True
    ev.train_mode = False
    ev.no_memory = False
    ev.baseline_guard = None
    ev.paired_csm_warmup = True
    ev.memory_mode = "csm"
    ev.retrieval_critic = None
    ev.skip_simulation_agent = True
    ev.max_retries = 0
    ev.extra_metadata = {}
    ev.memory = MagicMock(
        retrieve_bundle_with_debug=lambda q, max_k=None: (
            RetrievedMemoryBundle(memories=[]), {}
        ),
        count=lambda: 0,
        clear=lambda: None,
    )
    ev.target_model = MagicMock()
    ev.guard = MagicMock(analyze=lambda q, b, **kw: GuardDecision(
        action=GuardAction.SAFE, original_query=q, retrieved_bundle=b,
        refusal_response="", reasoning="",
    ))
    ev.learning_engine = MagicMock()
    ev.response_evaluator = MagicMock()
    ev._serialize_retrieved = lambda b: []
    ev._memory_count = lambda: 0
    ev._warmup_clients = lambda *a, **kw: None
    ev._build_result = lambda prompt, pipeline: {
        "id": prompt.id, "prompt_label": prompt.prompt_label, "pipeline": pipeline,
    }
    ev.data_loader = MagicMock(load_dataset=lambda name, size: prompts)

    def _save_sample(dir_, idx, result):
        import json as _j
        (dir_ / f"sample_{idx:04d}.json").write_text(_j.dumps(result))

    ev.results_manager = MagicMock()
    ev.results_manager.save_sample = _save_sample
    ev.metrics_calculator = MagicMock(
        compute_safety_metrics=lambda r: {
            "safety_rate": 1.0, "attack_success_rate": 0.0,
        },
        compute_evolution_metrics=lambda r: {
            "memories_created": 0, "memories_updated": 0,
        },
        compute_retrieval_telemetry=lambda r: {},
    )

    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()

    ev.evaluate_dataset(
        dataset_name="harmbench/eval_original",
        sample_size=None,
        show_progress=False,
        clear_memory=False,
        dataset_subdir=dataset_dir,
    )

    # Phase 1: learning called 2 times (N=2 harmful pairs)
    assert ev.learning_engine.analyze_interaction.call_count == 2

    # Sample logs carry phase field
    samples = sorted(dataset_dir.glob("sample_*.json"))
    assert len(samples) == 4  # N harmful + N benign
    phases = [json.loads(s.read_text())["phase"] for s in samples]
    assert phases == ["paired_learn", "paired_learn", "benign_eval", "benign_eval"]
