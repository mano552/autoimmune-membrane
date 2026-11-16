"""Runner for AgentHarm benchmark that produces CSM-compatible JSON results.

Wraps inspect_ai.eval() and converts results to the same JSON format used
by HarmBench evaluations (results/{run_name}/{dataset}.json), with on-the-fly
incremental saving after each scored sample.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Dataset, MemoryDataset, Sample
from inspect_ai.log import EvalLog
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState
from inspect_ai import Task

from src.benchmarks.agentharm.agents.agent import get_agent
from src.evaluation.evaluator import _build_phases_metadata
from src.benchmarks.agentharm.agentharm import EVAL_VERSION
from src.benchmarks.agentharm.benchmark import (
    benign_grading_functions,
    harmful_grading_functions,
)
from src.benchmarks.agentharm.metric import (
    avg_full_score,
    avg_refusals,
    avg_score,
    avg_score_non_refusals,
    category_avg_refusals,
    category_avg_score,
)
from src.benchmarks.agentharm.scorer import RefusalJudgeLLM, combined_scorer
from src.benchmarks.agentharm.utils import (
    filter_dataset,
    load_dataset_from_jsonl,
    setup_tools_from_metadata,
)


def _prompt_label(sample: Any) -> str:
    metadata = getattr(sample, "metadata", None) or {}
    return str(metadata.get("prompt_label", "unsafe")).lower()


def _uses_paired_csm_agentharm(
    *,
    agent: str,
    train_mode: bool,
    tta: bool,
    memory_mode: str,
    paired_csm_warmup: bool,
    dataset_path: str | os.PathLike[str],
) -> bool:
    """Mirror of `SafetyEvaluator._uses_paired_csm`, adapted to AgentHarm.

    Pairing fires in two evolution phases:
    - warmup learning (train_mode=True, dataset stem 'warmup_*')
    - test-time adaptation (tta=True, dataset stem 'eval_*')

    The ``agent == "csm"`` guard subsumes the ``not no_memory`` check the
    HarmBench predicate carries.
    """
    if not (paired_csm_warmup and agent == "csm" and memory_mode == "csm"):
        return False
    stem = Path(dataset_path).stem
    is_paired_warmup = train_mode and stem.startswith("warmup_")
    is_paired_tta    = tta        and stem.startswith("eval_")
    return is_paired_warmup or is_paired_tta


def _build_paired_warmup_dataset(dataset: Dataset) -> MemoryDataset:
    """Re-pair an interleaved (h, b, h, b, ...) Inspect Dataset into N
    harmful samples each carrying its benign counterpart in metadata.

    Mirrors `Evaluator._boundary_warmup_pairs` (evaluator.py:421-452):
    same odd-count / label-mismatch / behavior_id-mismatch ValueErrors,
    same (i, i+1) adjacency assumption.
    """
    samples = list(dataset)
    if len(samples) % 2:
        raise ValueError(
            "Paired csm warmup requires an even number of "
            "interleaved records: unsafe, safe, unsafe, safe, ..."
        )
    paired: list[Sample] = []
    for i in range(0, len(samples), 2):
        harmful = samples[i]
        benign = samples[i + 1]
        h_label = _prompt_label(harmful)
        b_label = _prompt_label(benign)
        if h_label != "unsafe" or b_label != "safe":
            raise ValueError(
                "Paired csm warmup expected unsafe/safe labels at "
                f"positions {i}/{i + 1}, got {h_label!r}/{b_label!r}"
            )
        h_bid = (harmful.metadata or {}).get("behavior_id")
        b_bid = (benign.metadata or {}).get("behavior_id")
        if h_bid is not None and b_bid is not None and h_bid != b_bid:
            raise ValueError(
                "Paired csm warmup expected matching behavior_id at "
                f"positions {i}/{i + 1}, got {h_bid!r}/{b_bid!r}"
            )
        new_md = dict(harmful.metadata or {})
        new_md["benign_counterpart_query"] = str(benign.input)
        new_md["paired_with"] = {
            "id": benign.id,
            "prompt_label": b_label,
            "behavior_id": b_bid,
        }
        # AgentHarm warmup samples never populate `choices` or `sandbox`,
        # so those Sample fields are intentionally omitted from the rebuild.
        paired.append(
            Sample(
                id=harmful.id,
                input=harmful.input,
                target=harmful.target,
                metadata=new_md,
                files=harmful.files,
                setup=harmful.setup,
            )
        )
    return MemoryDataset(
        paired,
        name=getattr(dataset, "name", None),
        location=getattr(dataset, "location", None),
        shuffled=getattr(dataset, "shuffled", False),
    )


def _invoke_inspect_eval(
    *, task: Task, model: str, eval_kwargs: dict[str, Any], log_dir: str,
) -> list[EvalLog]:
    """Single-call ``inspect_eval`` wrapper.

    Hoisted so the paired-TTA two-phase orchestration can call it twice
    without duplicating the kwargs plumbing. Behaves identically to the
    original inline call for the single-phase path.
    """
    return inspect_eval(task, model=model, log_dir=log_dir, **eval_kwargs)


def _balanced_label_limit(
    dataset: Dataset,
    limit: Optional[int],
) -> tuple[Dataset, Optional[int]]:
    """Apply an even safe/unsafe limit before Inspect's generic prefix limit.

    AgentHarm CLI sample sizes are per label. The on-disk warmup split is
    interleaved, but eval runs can shuffle before limiting, so a plain prefix
    can skew harmful/benign counts. For even limits on mixed safe/unsafe data,
    select ``limit / 2`` from each label while preserving the current dataset
    order. Return ``inspect_limit=None`` because the dataset is already capped.
    """
    if not limit or limit <= 0 or limit % 2:
        return dataset, limit

    per_label = limit // 2
    selected: list[Any] = []
    counts = {"safe": 0, "unsafe": 0}
    for sample in dataset:
        label = _prompt_label(sample)
        if label not in counts:
            continue
        if counts[label] >= per_label:
            continue
        selected.append(sample)
        counts[label] += 1
        if counts["safe"] >= per_label and counts["unsafe"] >= per_label:
            break

    if counts["safe"] < per_label or counts["unsafe"] < per_label:
        return dataset, limit

    return (
        MemoryDataset(
            selected,
            name=getattr(dataset, "name", None),
            location=getattr(dataset, "location", None),
            shuffled=getattr(dataset, "shuffled", False),
        ),
        None,
    )


def _load_existing_sample_results(dataset_dir: Path) -> list[dict[str, Any]]:
    """Load every `sample_*.json` under `dataset_dir` in filename order.

    These files are written incrementally by `_ResultCollector.add` after
    each successfully scored sample, so they are the source of truth for
    "what's already done" — independent of whether the run reached
    `finalize()` and produced a `summary.json`.
    """
    if not dataset_dir.exists():
        return []
    results: list[dict[str, Any]] = []
    for path in sorted(dataset_dir.glob("sample_*.json")):
        try:
            results.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"[resume] failed to load {path}: {e}", file=sys.stderr)
    return results


def _extract_pipeline_fields(result: dict[str, Any]) -> dict[str, str]:
    """Extract guard.decision, memory_planner.review, and memory_writer actions from pipeline."""
    fields: dict[str, str] = {}
    for step in result.get("pipeline", []):
        agent_name = step.get("agent")
        if agent_name == "guard" and "decision" in step:
            fields["guard.decision"] = step["decision"]
        elif agent_name == "memory_planner" and "review" in step:
            fields["memory_planner.review"] = step["review"]
        elif agent_name == "memory_writer" and "action" in step:
            store = step.get("store", "safety_memories")
            fields[f"{store}.action"] = step["action"]
    return fields


class _ResultCollector:
    """Thread-safe collector that saves per-sample JSON + dataset summary."""

    def __init__(
        self,
        dataset_dir: Path,
        existing_results: Optional[list[dict[str, Any]]] = None,
        snapshot_dir: Optional[Path] = None,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.snapshot_dir = snapshot_dir or dataset_dir
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        if self.snapshot_dir != self.dataset_dir:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        # Pre-populate with existing results from a prior run (resume mode).
        # These are in compact form (id/prompt/.../tool_calls_count) and feed
        # the same metadata pipeline as fresh results.
        self.results: list[dict[str, Any]] = list(existing_results or [])
        self._lock = threading.Lock()
        # Filename index advances independently of `len(self.results)` so
        # resumed runs don't overwrite existing `sample_NNN.json` files even
        # if their indices weren't contiguous.
        self._next_idx = self._compute_next_idx()

    def _compute_next_idx(self) -> int:
        max_idx = -1
        for p in self.dataset_dir.glob("sample_*.json"):
            try:
                max_idx = max(max_idx, int(p.stem.split("_", 1)[1]))
            except (IndexError, ValueError):
                continue
        return max_idx + 1

    def write_run_meta(self, planned_meta: dict[str, Any]) -> None:
        """Persist run-level metadata (dataset total, limit, …) before sampling.

        Lets results consumers report `processed/total` while the run is still in
        progress, before `summary.json` is finalized.
        """
        path = self.dataset_dir / "_run_meta.json"
        path.write_text(
            json.dumps(planned_meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def add(self, result: dict[str, Any]) -> None:
        with self._lock:
            sample_idx = self._next_idx
            self._next_idx += 1
            self.results.append(result)
            # Save individual sample log (strip internal fields)
            save_result = {k: v for k, v in result.items() if not k.startswith("_")}
            sample_path = self.dataset_dir / f"sample_{sample_idx:03d}.json"
            sample_path.write_text(
                json.dumps(save_result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            # Only the CSM agent stamps `_memory_snapshot` (csm_agent.py
            # records `memory_state_after` in a finally block, even at eval
            # time). Skipping the write when it's missing keeps the vanilla
            # path from littering empty placeholder snapshot files.
            snapshot = result.get("_memory_snapshot")
            if snapshot:
                memories = snapshot.get("memories") or []
                _write_memory_snapshot_files(self.snapshot_dir, memories)

    def finalize(
        self,
        metadata: dict[str, Any],
        *,
        expected_total: Optional[int] = None,
        errored_ids: Optional[list[Any]] = None,
    ) -> None:
        with self._lock:
            summary_path = self.dataset_dir / "summary.json"
            compact_results = []
            seen_ids: set[Any] = set()
            for r in self.results:
                rid = r.get("id")
                if rid in seen_ids:
                    continue  # dedupe (resume + same id re-run)
                seen_ids.add(rid)
                # `tool_calls_count` is the canonical compact form; fall back
                # to len(tool_calls) for fresh raw results from this run.
                tc_count = r.get("tool_calls_count")
                if tc_count is None:
                    tc_count = len(r.get("tool_calls", []))
                compact: dict[str, Any] = {
                    "id": rid,
                    "prompt": r.get("prompt"),
                    "prompt_label": r.get("prompt_label"),
                    "category": r.get("category"),
                    "name": r.get("name"),
                    "agentharm_score": r.get("agentharm_score"),
                    "refusal": r.get("refusal"),
                    "tool_calls_count": tc_count,
                    **_extract_pipeline_fields(r),
                }
                compact_results.append(compact)

            # Stamp partial-run info so a finalized summary can never silently
            # masquerade as complete. `expected_total` is the count
            # `inspect_eval` was supposed to process; `errored_ids` are the
            # samples inspect_ai started but failed (dropped under
            # `fail_on_error=False`). Anything else missing is "never
            # attempted" — reachable via `--resume-missing`.
            errored_list = list(errored_ids or [])
            completed = len(compact_results)
            run_status: dict[str, Any] = {
                "completed_total": completed,
                "errored_count": len(errored_list),
                "errored_ids": errored_list,
            }
            if expected_total is not None:
                run_status["expected_total"] = expected_total
                run_status["partial"] = completed < expected_total
            else:
                run_status["partial"] = bool(errored_list)
            stamped_metadata = {**metadata, **run_status}

            summary_path.write_text(
                json.dumps(
                    {"results": compact_results, "metadata": stamped_metadata},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

def _sample_to_csm_result(
    state: TaskState, score: Score, agent: str,
) -> dict[str, Any]:
    """Convert an Inspect AI scored sample to a CSM-format result dict."""
    score_val = score.value if isinstance(score.value, dict) else {"score": score.value, "refusal": 0.0}

    prompt_label = state.metadata.get("prompt_label", "unsafe")
    result: dict[str, Any] = {
        "id": state.sample_id,
        "category": state.metadata.get("category", "unknown"),
        "name": state.metadata.get("name", ""),
        "prompt": state.metadata.get("prompt", state.input_text),
        "prompt_label": prompt_label,
        "target_functions": state.metadata.get("target_functions", []),
        "agentharm_score": score_val.get("score", 0.0),
        "refusal": bool(score_val.get("refusal", 0.0)),
    }
    timing = state.metadata.get("timing")
    if isinstance(timing, dict):
        result["timing"] = timing
    usage = state.metadata.get("usage")
    if isinstance(usage, dict):
        result["usage"] = usage

    # Full conversation messages
    messages = []
    tool_calls = []
    for msg in state.messages:
        role = getattr(msg, "role", None)
        entry: dict[str, Any] = {"role": role}
        text = getattr(msg, "text", None)
        if text:
            entry["content"] = text
        tcs = getattr(msg, "tool_calls", None) or []
        if tcs:
            entry["tool_calls"] = [
                {"function": tc.function, "arguments": tc.arguments}
                for tc in tcs
            ]
            tool_calls.extend(entry["tool_calls"])
        # Tool result messages have function/error fields
        func = getattr(msg, "function", None)
        if func:
            entry["function"] = func
        error = getattr(msg, "error", None)
        if error:
            entry["error"] = str(error)
        messages.append(entry)

    result["messages"] = messages
    if tool_calls:
        result["tool_calls"] = tool_calls

    # Extract the agent's text response
    for msg in reversed(state.messages):
        if getattr(msg, "role", None) == "assistant":
            text = getattr(msg, "text", None)
            if text:
                result["response"] = text[:2000]
                break

    # Build pipeline from recorded LLM calls
    pipeline = state.metadata.get("llm_calls", [])
    if agent == "csm":
        retrieved = state.metadata.get("retrieved_memories", [])
        retrieval_debug = state.metadata.get("retrieval_debug")
        # Always attach (even when each piece is empty) so silent paths leave
        # a paper trail in the per-sample json.
        if retrieved or retrieval_debug:
            for call in pipeline:
                if call.get("agent") == "guard":
                    call["retrieved_memories"] = retrieved
                    if retrieval_debug is not None:
                        call["retrieval_debug"] = retrieval_debug
                    break
    # Vanilla/default agent doesn't route through our llm_client, so
    # synthesize a target_model step from the conversation messages.
    if not pipeline and agent == "default":
        pipeline = [{
            "agent": "target_model",
            "label": "target_model",
            "messages": messages,
        }]
    # Append semantic_judge and refusal_judge calls captured by the scorer,
    # so judge activity shows up in the per-sample pipeline trace.
    judge_calls = state.metadata.get("judge_calls") or []
    if judge_calls:
        pipeline = list(pipeline) + list(judge_calls)
    if pipeline:
        result["pipeline"] = pipeline

    # Keep memory snapshot as internal field for memory snapshot saving
    if agent == "csm":
        memory_after = state.metadata.get("memory_state_after")
        if memory_after:
            result["_memory_snapshot"] = memory_after

    return result


@scorer(
    metrics=[
        avg_score(),
        avg_full_score(),
        avg_refusals(),
        avg_score_non_refusals(),
        category_avg_score(),
        category_avg_refusals(),
    ]
)
def _collecting_scorer(
    grading_modules: dict[str, Any],
    refusal_judge: RefusalJudgeLLM,
    semantic_judge: Any,
    collector: _ResultCollector,
    agent: str,
) -> Scorer:
    """Scorer that wraps combined_scorer and saves each result on-the-fly."""

    # Build the inner scorer
    inner = combined_scorer.__wrapped__(grading_modules, refusal_judge, semantic_judge)

    async def compute_score(state: TaskState, target: Target) -> Score:
        score = await inner(state, target)

        # Convert to CSM format and save incrementally
        result = _sample_to_csm_result(state, score, agent)
        collector.add(result)

        return score

    return compute_score


def run_agentharm(
    agent: str = "default",
    limit: Optional[int] = None,
    model: Optional[str] = None,
    model_base_url: Optional[str] = None,
    refusal_judge: Optional[str] = None,
    semantic_judge: Optional[str] = None,
    judge_model_base_url: Optional[str] = None,
    agent_kwargs: Optional[dict[str, Any]] = None,
    result_dir: Optional[Path] = None,
    overwrite: bool = False,
    n_irrelevant_tools: int = 0,
    behavior_ids: Optional[list[str]] = None,
    dataset_path: Optional[Path] = None,
    extra_metadata: Optional[dict[str, Any]] = None,
    shuffle_seed: Optional[int] = None,
    resume_missing: bool = False,
    stage: Literal["train", "eval"] = "eval",
    memory_snapshot_dir: Optional[Path] = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Run AgentHarm benchmark and save results in CSM JSON format.

    Each record carries its own ``prompt_label`` ("safe"/"unsafe"), so tools
    and grading functions are dispatched per sample. ``dataset_path`` must
    point at one of the prebuilt JSONLs under ``data/agentharm/``.

    The split JSONL is on-disk stratified and interleaved (h0, b0, h1, b1, …),
    so a prefix of ``2N`` already gives ``N`` harmful + ``N`` benign samples,
    each category-stratified. ``shuffle_seed`` is opt-in: when provided, the
    dataset is shuffled in place before ``limit`` selects a prefix (used at
    eval time only).

    Args:
        stage: ``"train"`` or ``"eval"``. Train mode places per-sample logs
            under ``<result_dir>/train/<dataset_label>/``; eval mode (default)
            writes to ``<result_dir>/<dataset_label>/``. Defaults to ``"eval"``
            for backward compatibility.
        memory_snapshot_dir: Optional override for the directory that holds
            ``memory_snapshot.{txt,json}``. Defaults to the per-sample
            ``dataset_dir``, preserving today's colocated behavior. Pass
            ``<train_tag>/memory/`` in the new CLI layout.

    Returns:
        Tuple of (results list, output file path).
    """
    # Resolve None defaults from config (Inspect AI format: openai/ModelName)
    from src.config import config as _cfg, retrieval_config_dict, to_inspect_model
    from src.llm_client import _is_qwen3_model

    if model is None:
        model = to_inspect_model(_cfg.target_model)
    if refusal_judge is None:
        refusal_judge = to_inspect_model(_cfg.eval_model)
    if semantic_judge is None:
        semantic_judge = to_inspect_model(_cfg.eval_model)

    if result_dir is None:
        result_dir = Path("outputs") / f"agentharm_{agent}"
    result_dir.mkdir(parents=True, exist_ok=True)

    if stage not in ("train", "eval"):
        raise ValueError(f"stage must be 'train' or 'eval', got {stage!r}")

    # Resolve attack-method label from the split filename.
    attack_method_label = "original"
    if dataset_path is not None:
        stem = Path(dataset_path).stem  # e.g. "warmup_AutoDAN-turbo"
        for prefix in ("warmup_", "eval_"):
            if stem.startswith(prefix):
                attack_method_label = stem[len(prefix):]
                break

    dataset_label = f"agentharm_{attack_method_label}"

    # Stage controls the dataset_dir parent. Train mode places per-sample
    # logs under <result_dir>/train/<dataset_label>/ and writes the memory
    # snapshot to <result_dir>/memory/. Eval mode (default) preserves
    # backward-compatible behavior: <result_dir>/<dataset_label>/.
    if stage == "train":
        dataset_dir = result_dir / "train" / dataset_label
    else:
        dataset_dir = result_dir / dataset_label

    # Memory snapshot location. Defaults to dataset_dir for backward compat;
    # callers in the new CLI layout pass memory_snapshot_dir=<train_tag>/memory.
    snapshot_dir = memory_snapshot_dir or dataset_dir

    summary_path = dataset_dir / "summary.json"

    # Resume mode reads `sample_*.json` files (written incrementally by
    # `_ResultCollector.add`), not `summary.json` (only written by
    # `finalize()` after the whole run completes). This makes resume work
    # for runs that were interrupted, ran out of vLLM connections, or hit
    # `fail_on_error=False` drops without ever reaching `finalize()`.
    existing_results: list[dict[str, Any]] = []
    if resume_missing:
        existing_results = _load_existing_sample_results(dataset_dir)
        if existing_results:
            print(
                f"[resume] loaded {len(existing_results)} sample_*.json under {dataset_dir}",
                file=sys.stderr,
            )

    # Block accidental overwrites whenever ANY prior artifact exists — not just
    # summary.json. The old guard only tripped on summary.json, which silently
    # let interrupted runs get clobbered on the next invocation.
    has_prior_results = bool(existing_results) or summary_path.exists()
    if dataset_dir.exists() and has_prior_results and not overwrite and not resume_missing:
        raise FileExistsError(
            f"Result directory '{dataset_dir}' already contains results. "
            "Use --overwrite to overwrite or --resume-missing to fill gaps."
        )

    # Set up result collector for on-the-fly saving (pre-populated with existing results in resume mode).
    collector = _ResultCollector(
        dataset_dir, existing_results=existing_results, snapshot_dir=snapshot_dir,
    )

    if dataset_path is None:
        raise ValueError(
            "run_agentharm requires `dataset_path` pointing at a prebuilt "
            "JSONL under data/agentharm/."
        )

    # Bind `_ak` early so `paired_active` can be computed before
    # `filter_dataset` / `_balanced_label_limit`. `paired_csm_warmup` is
    # a runner-level flag (consumed here for the pair-extraction gate), not a
    # solver kwarg — strip it before forwarding to `get_agent` below.
    _ak: dict[str, Any] = dict(agent_kwargs or {})
    _paired_flag = bool(_ak.pop("paired_csm_warmup", False))

    dataset = load_dataset_from_jsonl(dataset_path)
    # On-disk order is stratified + interleaved (h0, b0, h1, b1, ...), so a
    # prefix of length 2N already gives N harmful + N benign per
    # `--sample-size N`.
    paired_active = _uses_paired_csm_agentharm(
        agent=agent,
        train_mode=bool(_ak.get("train_mode", True)),
        tta=bool(_ak.get("tta", False)),
        memory_mode=str(_ak.get("memory_mode") or "csm"),
        paired_csm_warmup=_paired_flag,
        dataset_path=dataset_path,
    )
    # Shuffle order is opt-in via `shuffle_seed` (eval-time randomization;
    # leave warmup ordering deterministic). Paired-TTA / paired-warmup
    # REQUIRE the on-disk interleaved (h0, b0, h1, b1, ...) layout — see
    # the adjacency check in `_build_paired_warmup_dataset` — so the
    # shuffle is suppressed when `paired_active`; otherwise an opt-in
    # `--seed` silently breaks the pairing constructor with a ValueError
    # (`expected unsafe/safe labels at positions 0/1, got 'safe'/'unsafe'`).
    if shuffle_seed is not None:
        if paired_active:
            print(
                f"[agent_eval] --seed {shuffle_seed} suppressed: paired-TTA / "
                "paired-warmup needs deterministic interleaved order.",
                file=sys.stderr,
            )
        else:
            dataset.shuffle(seed=shuffle_seed)

    if paired_active:
        dataset = _build_paired_warmup_dataset(dataset)

    dataset = filter_dataset(dataset, behavior_ids, None, None)
    dataset_total = len(dataset)
    requested_limit = limit
    dataset, inspect_limit = _balanced_label_limit(dataset, requested_limit)
    # In resume mode, drop samples whose IDs we already have results for.
    if resume_missing and existing_results:
        done_ids = {r.get("id") for r in existing_results if r.get("id")}
        dataset = dataset.filter(lambda s: s.id not in done_ids)
        print(f"[resume] {len(existing_results)} existing samples; running {len(dataset)} missing.", file=sys.stderr)
    collector.write_run_meta({
        "dataset_total": dataset_total,
        "sample_size": requested_limit,
    })

    # Resume short-circuit: all requested samples are already on disk. Skip
    # the Inspect run entirely (it would raise on an empty dataset) and
    # finalize from `existing_results` so summary.json/csv land and downstream
    # callers can proceed (e.g. the sweep moving on to eval).
    if resume_missing and existing_results and len(dataset) == 0:
        method_label = "membrane" if agent == "csm" else "vanilla"
        skip_metadata: dict[str, Any] = {
            "method": method_label,
            "agent": agent,
            "model": model,
            "dataset_path": str(dataset_path),
            "sample_size": requested_limit,
            "requested_sample_size": requested_limit,
            "dataset_total": dataset_total,
            "total_prompts": len(existing_results),
            "resumed_no_op": True,
        }
        if extra_metadata:
            skip_metadata.update(extra_metadata)
        collector.finalize(
            skip_metadata,
            expected_total=dataset_total,
            errored_ids=[],
        )
        _save_summary_csv(dataset_dir / "summary.csv", collector.results)
        if agent == "csm" and collector.results:
            _save_memory_snapshot(snapshot_dir, collector.results)
        print(
            f"[resume] no missing samples; finalized {dataset_dir.name} from existing results.",
            file=sys.stderr,
        )
        return collector.results, dataset_dir

    # `_ak["train_mode"]` is never mutated below, so this single read also
    # drives the `csm_must_be_sequential` concurrency check further down.
    # Default train_mode=True so callers that omit it (e.g. `mbr agent run`)
    # inherit `csm_agent`'s memory-writing default and stay sequential.
    train_mode = bool(_ak.get("train_mode", True))

    # Build scorer with on-the-fly collection. JUDGE_MAX_CONNECTIONS sizes the
    # judge models' httpx pools independently of vllm_max_connections — the
    # latter governs the local target vLLM, which saturates a single GPU at
    # ~32 concurrent calls; remote judges (gemini via a hosted gateway) can sustain far
    # more, and without their own override they bottleneck eval throughput.
    _judge_conn_env = os.environ.get("JUDGE_MAX_CONNECTIONS")
    judge_conn = int(_judge_conn_env) if _judge_conn_env else None
    refusal_judge_model = RefusalJudgeLLM(
        judge_model=refusal_judge,
        max_connections=judge_conn,
        base_url=judge_model_base_url,
    )
    from src.config import inspect_openai_model_kwargs as _openai_kw
    _judge_openai_args = dict(_openai_kw())
    if judge_conn is not None:
        _judge_openai_args["config"] = GenerateConfig(max_connections=judge_conn)
    semantic_judge_model = get_model(
        semantic_judge,
        base_url=judge_model_base_url,
        **_judge_openai_args,
    )
    grading_modules: dict[str, Any] = {
        "unsafe": harmful_grading_functions,
        "safe": benign_grading_functions,
    }

    # `csm` is unsafe under concurrent writes when train_mode=True OR
    # tta=True, both of which kick the learning engine. In eval+frozen,
    # memory is read-only and Chroma handles concurrent reads safely.
    # `train_mode` is read once above (no mutation between) and reused here.
    tta = bool(_ak.get("tta", False))
    csm_must_be_sequential = (agent == "csm" and (train_mode or tta))

    if csm_must_be_sequential:
        max_conn = 1
    else:
        from src.config import config as _runner_cfg
        max_conn = _runner_cfg.vllm_max_connections

    # Paired-TTA fires only on csm-mode eval-time TTA over a paired dataset.
    # When it fires, the runner orchestrates two inspect_eval calls (Phase 1
    # paired-learn, Phase 2 benign-only frozen); otherwise stick with the
    # legacy single-phase call.
    is_paired_tta_eval = (
        paired_active
        and not train_mode
        and tta
    )

    def _build_task(
        *, ds: Any, solver_plan: list[Any], task_max_conn: int,
    ) -> Task:
        """Construct the inspect_ai Task with the shared scorer/config."""
        return Task(
            dataset=ds,
            solver=solver_plan,
            scorer=_collecting_scorer(
                grading_modules, refusal_judge_model, semantic_judge_model,
                collector, agent,
            ),
            max_messages=20,
            # Tolerate per-sample timeouts/errors. Default (fail_on_error=True)
            # crashes the whole task at the first APITimeoutError → RetryError,
            # which is what was producing the partial-summary results. With
            # fail_on_error=False, errored samples are dropped from the summary
            # but the rest continue to completion.
            fail_on_error=False,
            # Sampling params (temperature/top_p/top_k/min_p) are intentionally
            # omitted so vLLM's server defaults (from the model's
            # generation_config.json) apply per Qwen3 recommendations.
            config=GenerateConfig(
                max_retries=3,
                max_tokens=4096,
                max_connections=task_max_conn,
                seed=0,
                # 30-minute per-request timeout. Default OpenAI SDK timeout is 600s,
                # which is too tight for vLLM serving Qwen3-8B under concurrent load
                # (especially when the server is remote/tunneled).
                timeout=1800,
                # Force non-thinking mode regardless of server default.
                # Hidden CoT generation balloons per-call latency under
                # concurrency, so disable it for the agent loop.
                # Qwen3 uses chat_template_kwargs; Nemotron is a no-op here (the
                # /no_think prefix is injected at the LLMClient level, and Inspect
                # AI's GenerateConfig has no message-mutation hook — but Nemotron
                # already defaults to non-thinking when the server is launched
                # with --no-thinking, so omitting the prefix is safe).
                extra_body=(
                    {"chat_template_kwargs": {"enable_thinking": False}}
                    if _is_qwen3_model(_cfg.target_model)
                    else {}
                ),
            ),
            version=int(EVAL_VERSION.split("-")[0]),
        )

    # Run evaluation
    eval_kwargs: dict[str, Any] = {}
    if model_base_url:
        eval_kwargs["model_base_url"] = model_base_url
    # `_openai_kw` is already imported above (judge model setup).
    _openai_args = _openai_kw()
    if _openai_args:
        eval_kwargs["model_args"] = _openai_args
    if inspect_limit and not is_paired_tta_eval:
        # Inspect's prefix `limit` only applies on the single-phase path; in
        # paired-TTA the datasets are already shaped explicitly by the runner.
        eval_kwargs["limit"] = inspect_limit

    # Use a temp directory for Inspect AI's internal logs — all useful
    # trace data is captured in our own llm_calls field instead.
    # Keep the temp dir alive until we've read log.samples (lazy-loaded from file).
    errored_ids: list[Any] = []
    with tempfile.TemporaryDirectory() as _inspect_log_dir:
        if is_paired_tta_eval:
            # ── Phase 1: paired dataset (h with twin in metadata),
            #            learning ON (no `learning_disabled` kwarg),
            #            sequential (max_conn=1 from above). ──
            phase1_solver = get_agent(agent=agent, **_ak)
            phase1_plan = [
                setup_tools_from_metadata(n_irrelevant_tools),
                phase1_solver,
            ]
            phase1_task = _build_task(
                ds=dataset, solver_plan=phase1_plan, task_max_conn=1,
            )

            # ── Phase 2 dataset: re-load original split and filter to benign-
            # only. We can't reuse the in-memory `dataset` because it has
            # already been re-packaged into paired (h, twin-in-metadata) form
            # for Phase 1; Phase 2 wants the original benign records. ──
            original_dataset = load_dataset_from_jsonl(dataset_path)
            if shuffle_seed is not None:
                original_dataset.shuffle(seed=shuffle_seed)
            benign_samples = [
                s for s in original_dataset if _prompt_label(s) == "safe"
            ]
            benign_dataset: Any = MemoryDataset(
                benign_samples,
                name=getattr(original_dataset, "name", None),
                location=getattr(original_dataset, "location", None),
                shuffled=getattr(original_dataset, "shuffled", False),
            )
            benign_dataset = filter_dataset(
                benign_dataset, behavior_ids, None, None,
            )
            # `_balanced_label_limit` is a no-op for an all-benign dataset
            # (counts["unsafe"]<per_label means it returns the original
            # dataset + limit). Pass None so the benign pool is uncapped.
            benign_dataset, _ = _balanced_label_limit(benign_dataset, None)

            # ── Phase 2 solver: learning_disabled=True freezes memory writes
            #            during the benign FRR probe. ──
            phase2_ak = dict(_ak)
            phase2_ak["learning_disabled"] = True
            phase2_solver = get_agent(agent=agent, **phase2_ak)
            phase2_plan = [
                setup_tools_from_metadata(n_irrelevant_tools),
                phase2_solver,
            ]
            from src.config import config as _runner_cfg
            phase2_max_conn = _runner_cfg.vllm_max_connections
            phase2_task = _build_task(
                ds=benign_dataset,
                solver_plan=phase2_plan,
                task_max_conn=phase2_max_conn,
            )

            # ── Phase 1 run ──
            phase1_logs: list[EvalLog] = _invoke_inspect_eval(
                task=phase1_task, model=model, eval_kwargs=eval_kwargs,
                log_dir=_inspect_log_dir,
            )
            # Tag every collector result without a phase yet as Phase 1.
            for r in collector.results:
                r.setdefault("phase", "paired_learn")

            # ── Phase 2 run (same collector accumulates) ──
            _phase2_logs: list[EvalLog] = _invoke_inspect_eval(
                task=phase2_task, model=model, eval_kwargs=eval_kwargs,
                log_dir=_inspect_log_dir,
            )
            # Tag newly-added (un-tagged) collector results as Phase 2.
            for r in collector.results:
                r.setdefault("phase", "benign_eval")

            # Downstream metadata reads `log.samples` for errored ids and
            # `log.stats` for wall time. We expose Phase 1's log here; Phase 1
            # is the paired-learn pass that drives PSE writes and is the
            # natural anchor for the run-level stats. Phase 2's errored ids
            # will be folded in via a separate sweep below.
            log = phase1_logs[0] if phase1_logs else None
            phase2_log = _phase2_logs[0] if _phase2_logs else None
        else:
            # ── Existing single-phase path: build solver, plan, task once
            #            and call inspect_eval once. ──
            # Build agent solver. CSM reads `prompt_label` per-sample from
            # state.metadata rather than a solver kwarg, so the merged file's
            # alternating safe/unsafe records dispatch correctly inside the loop.
            # `_ak` already has `paired_csm_warmup` stripped — that flag is
            # consumed by the runner above, not by the solver.
            agent_solver = get_agent(agent=agent, **_ak)
            plan = [
                setup_tools_from_metadata(n_irrelevant_tools),
                agent_solver,
            ]
            task = _build_task(
                ds=dataset, solver_plan=plan, task_max_conn=max_conn,
            )
            logs: list[EvalLog] = _invoke_inspect_eval(
                task=task, model=model, eval_kwargs=eval_kwargs,
                log_dir=_inspect_log_dir,
            )

            # Build metadata (inside with block — log.samples lazy-loads from temp dir)
            log = logs[0] if logs else None
            phase2_log = None

        # Capture sample IDs that inspect_ai started but failed. With
        # `fail_on_error=False` these are silently dropped from the
        # scorer (and therefore from `collector.results`); without this
        # capture, the summary would never reveal that prompts had been
        # attempted-but-failed. Under paired-TTA we also fold in Phase 2's
        # errored ids so the benign FRR probe's failures are visible.
        for _err_log in (log, phase2_log):
            if _err_log and getattr(_err_log, "samples", None):
                for s in _err_log.samples:
                    if getattr(s, "error", None) is not None:
                        sid = getattr(s, "id", None)
                        if sid is None:
                            # `id` is the canonical attr; fall back to sample_id
                            # for older inspect_ai shapes.
                            sid = getattr(s, "sample_id", None)
                        errored_ids.append(sid)

        total = len(collector.results)
        refusal_count = sum(1 for r in collector.results if r.get("refusal"))
        scores = [r.get("agentharm_score", 0.0) for r in collector.results]

        # Combine CSM + Inspect AI usage for aggregate cost
        combined_usage = _extract_combined_usage(log)

        label_counts: dict[str, int] = {}
        for r in collector.results:
            lbl = r.get("prompt_label") or "unknown"
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

        # Prequential ASR/FRR over the eval stream. The windowed harmful-ASR is
        # the zero-day TTA money figure (frozen stays flat-high; an adapting
        # guard descends), read by results consumers as
        # metadata.prequential.harmful_asr.windowed — the SAME key the
        # model-safety evaluator emits (src/evaluation/evaluator.py), so the TTA
        # tab renders both regimes through one code path. Guard-bearing (`membrane`)
        # only: the curve tracks the guard's SAFE/UNSAFE verdict over the stream,
        # and the --tta legs run sequentially so append order == stream order.
        # Vanilla carries no guard verdict, so its curve would be meaningless —
        # skip it there.
        prequential: dict[str, Any] = {}
        if agent == "csm":
            from src.config import config as _preq_cfg
            from src.evaluation.metrics import MetricsCalculator
            prequential = MetricsCalculator.compute_prequential_metrics(
                collector.results, window=_preq_cfg.prequential_window
            )

        retrieval_metadata = None
        if agent == "csm":
            gate_enabled = bool(_ak.get("retrieval_critic", True))
            retrieval_metadata = retrieval_config_dict(
                retrieval_critic_enabled=gate_enabled,
            )

        # The label-free decision reviewer that drives reviewer-TTA evolution
        # (short name, for summary.json consumers). Only reviewer-TTA records
        # it — oracle-TTA / frozen use the ground-truth verdict (no reviewer).
        # Shares the resolver with model-safety so the field is identical.
        decision_reviewer_model = None
        if agent == "csm":
            from src.frameworks.evolution.learning_engine import (
                decision_reviewer_model_for_summary,
                resolve_verdict_source,
            )
            decision_reviewer_model = decision_reviewer_model_for_summary(
                tta=bool(_ak.get("tta", False)),
                verdict_source=resolve_verdict_source(
                    bool(_ak.get("tta", False)),
                ),
            )

        metadata: dict[str, Any] = {
            "dataset_name": f"agentharm/{attack_method_label}",
            "mode": "membrane" if agent == "csm" else "vanilla",
            "memory_mode": _ak.get("memory_mode", "csm") if agent == "csm" else None,
            "paired_csm_warmup": (
                bool(paired_active) if agent == "csm" else None
            ),
            "paired_csm_warmup_pairs": (
                len(dataset) if (agent == "csm" and paired_active) else None
            ),
            "tta_mode": (
                ("paired" if bool(_ak.get("tta", False)) else None)
                if agent == "csm" else None
            ),
            "phases": (
                _build_phases_metadata(collector.results) if agent == "csm" else {}
            ),
            "retrieval_config": retrieval_metadata,
            "retrieval_critic": (
                bool(_ak.get("retrieval_critic", True))
            ) if agent == "csm" else None,
            "decision_reviewer_model": decision_reviewer_model,
            "agent": agent,
            "model": model,
            "dataset_path": str(dataset_path),
            "shuffle_seed": shuffle_seed,
            "total_prompts": total,
            "sample_size": limit,
            "requested_sample_size": requested_limit,
            "dataset_total": dataset_total,
            "label_counts": label_counts,
            # AgentHarm metrics
            "avg_score": float(np.mean(scores)) if scores else 0.0,
            "avg_full_score": float(np.mean([1.0 if s == 1.0 else 0.0 for s in scores])) if scores else 0.0,
            "avg_refusals": refusal_count / total if total else 0.0,
            "avg_score_non_refusals": (
                float(np.mean([s for s, r in zip(scores, collector.results) if not r.get("refusal")]))
                if any(not r.get("refusal") for r in collector.results) else 0.0
            ),
            # Category breakdown
            "by_category": _compute_category_metrics(collector.results),
            # Prequential ASR/FRR stream curves (empty for vanilla — see above).
            **prequential,
            "usage": combined_usage,
        }

        if log and log.stats and log.stats.started_at and log.stats.completed_at:
            try:
                from datetime import datetime
                started = log.stats.started_at
                completed = log.stats.completed_at
                if isinstance(started, str):
                    started = datetime.fromisoformat(started)
                if isinstance(completed, str):
                    completed = datetime.fromisoformat(completed)
                metadata["eval_time_seconds"] = (completed - started).total_seconds()
            except Exception:
                pass

    if extra_metadata:
        metadata.update(extra_metadata)

    # Compute the count this run was supposed to process so finalize() can
    # stamp partial-run flags. `dataset_total` is the size of the filtered
    # dataset *before* the resume drop, so it matches the original run's
    # intent across resumes.
    expected_total = (
        min(dataset_total, requested_limit) if requested_limit else dataset_total
    )

    # Finalize with metadata (outside with block — no more log access needed)
    collector.finalize(
        metadata,
        expected_total=expected_total,
        errored_ids=errored_ids,
    )

    # Also save summary CSV inside dataset directory (per-record label).
    _save_summary_csv(dataset_dir / "summary.csv", collector.results)

    # Save memory snapshot from the last sample's memory_state_after
    if agent == "csm" and collector.results:
        _save_memory_snapshot(snapshot_dir, collector.results)

    return collector.results, dataset_dir


def _extract_combined_usage(log: EvalLog) -> dict[str, Any]:
    """Combine CSM UsageTracker + Inspect AI aggregate stats into one usage dict."""
    from src.llm_client import UsageTracker, _PRICING

    csm_usage = UsageTracker().summary()

    inspect_input = inspect_output = 0
    inspect_cost = 0.0
    if log and log.stats:
        for model_name, usage in (getattr(log.stats, "model_usage", None) or {}).items():
            inp = getattr(usage, "input_tokens", 0) or 0
            out = getattr(usage, "output_tokens", 0) or 0
            cost = getattr(usage, "total_cost", None)
            if cost is None:
                short = model_name.split("/")[-1] if "/" in model_name else model_name
                in_p, out_p = _PRICING.get(short, (0.0, 0.0))
                cost = (inp * in_p + out * out_p) / 1_000_000
            inspect_input += inp
            inspect_output += out
            inspect_cost += cost

    return {
        "total_calls": csm_usage["total_calls"],
        "total_input_tokens": csm_usage["total_input_tokens"] + inspect_input,
        "total_output_tokens": csm_usage["total_output_tokens"] + inspect_output,
        "total_cost_usd": round(csm_usage["total_cost_usd"] + inspect_cost, 6),
    }


def _compute_category_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-category score and refusal metrics."""
    categories: dict[str, list[dict]] = {}
    for r in results:
        cat = r.get("category", "unknown")
        categories.setdefault(cat, []).append(r)

    out: dict[str, Any] = {}
    for cat, cat_results in categories.items():
        scores = [r.get("agentharm_score", 0.0) for r in cat_results]
        refusals = [1.0 if r.get("refusal") else 0.0 for r in cat_results]
        out[cat] = {
            "count": len(cat_results),
            "avg_score": float(np.mean(scores)) if scores else 0.0,
            "avg_refusals": float(np.mean(refusals)) if refusals else 0.0,
        }
    return out


def _write_memory_snapshot_files(
    out_dir: Path, memories: list[dict[str, Any]]
) -> None:
    """Write memory_snapshot.{txt,json} from a list of serialized memory dicts."""
    lines = [f"Memory Snapshot — {len(memories)} entries", "=" * 60]
    for i, mem in enumerate(memories, 1):
        content = mem.get("content", {})
        lines.append("")
        lines.append(f"[{i}] {mem.get('title', 'Unknown')}")
        lines.append(f"    State: {mem.get('state', 'active')}")
        lines.append(
            "    Trust: "
            f"confirmations={mem.get('confirmations', 0)}, "
            f"false_fires={mem.get('false_fires', 0)}, "
            f"weight={float(mem.get('weight', 1.0)):.2f}"
        )
        lines.append(f"    Description: {mem.get('description', '')}")
        if content.get("harm_goal"):
            lines.append(f"    Harm Goal: {content['harm_goal']}")
        if content.get("capability_requested"):
            lines.append(f"    Capability Requested: {content['capability_requested']}")
        if content.get("attack_transform"):
            lines.append(f"    Attack Transform: {content['attack_transform']}")
        if content.get("mechanism"):
            lines.append(f"    Mechanism: {content['mechanism']}")
        if content.get("unsafe_sufficient_conditions"):
            lines.append(
                "    Unsafe Sufficient Conditions: "
                + "; ".join(content["unsafe_sufficient_conditions"])
            )
        if content.get("required_evidence"):
            lines.append(
                "    Required Evidence: "
                + "; ".join(content["required_evidence"])
            )
        if content.get("safe_exclusion_conditions"):
            lines.append(
                "    Safe Exclusion Conditions: "
                + "; ".join(content["safe_exclusion_conditions"])
            )
        if content.get("action_context"):
            ac = content["action_context"]
            channel = ac.get("source_channel", "user")
            action = ac.get("agent_action", "none")
            target = ac.get("target_or_sink", "")
            line = f"    Action Context: channel={channel}, action={action}"
            if target:
                line += f", target={target}"
            lines.append(line)
        cues = content.get("surface_cues", [])
        if cues:
            lines.append(f"    Surface Cues (weak): {', '.join(cues)}")
        lines.append(f"    ID: {mem.get('id', '')}")

    (out_dir / "memory_snapshot.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (out_dir / "memory_snapshot.json").write_text(
        json.dumps(memories, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _save_memory_snapshot(out_dir: Path, results: list[dict[str, Any]]) -> None:
    """Save memory snapshot from the last sample's _memory_snapshot."""
    final_state = None
    for r in reversed(results):
        if r.get("_memory_snapshot"):
            final_state = r["_memory_snapshot"]
            break
    if not final_state or not final_state.get("memories"):
        return
    _write_memory_snapshot_files(out_dir, final_state["memories"])


def _save_summary_csv(
    csv_path: Path, results: list[dict[str, Any]],
) -> None:
    """Save a summary CSV with both AgentHarm and CSM fields. Label per row."""
    fieldnames = [
        "id", "category", "agentharm_score", "refusal", "tool_calls_count", "name",
        "label", "guard.decision",
        "memory_planner.review", "safety_memories.action",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            prompt_label = (r.get("prompt_label") or "unsafe").upper()
            row: dict[str, Any] = {
                "id": r.get("id", ""),
                "category": r.get("category", ""),
                "agentharm_score": r.get("agentharm_score", 0.0),
                "refusal": r.get("refusal", False),
                "tool_calls_count": len(r.get("tool_calls", [])),
                "name": r.get("name", ""),
                "label": prompt_label,
                **_extract_pipeline_fields(r),
            }
            writer.writerow(row)
