"""Main evaluation orchestrator with guard-agent-based pipeline."""

from __future__ import annotations

import logging
import random
import threading
import time
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, MofNCompleteColumn, TimeRemainingColumn
from rich.table import Table

from src.frameworks.inference.guard import Guard
from src.frameworks.inference.target_model import TargetModel
from src.frameworks.evolution.learning_engine import (
    LearningEngine,
    decision_reviewer_model_for_summary,
)
from src.frameworks.evaluation.response_evaluator import ResponseEvaluator
from src.memory.vector_store import MemoryManager
from src.memory.retrieval_critic import LLMRetrievalCritic
from src.evaluation.data_loader import DataLoader, JailbreakPrompt
from src.evaluation.metrics import MetricsCalculator, _is_unsafe
from src.evaluation.results import ResultsManager
from src.schema import EvalVerdict, GuardAction, RetrievedMemoryBundle
from src.config import config, retrieval_config_dict
from src.llm_client import (
    UsageTracker, CallRecorder, CallBuffer, _active_call_buffer, usage_stage,
)

console = Console()
logger = logging.getLogger(__name__)


def shuffle_pairs_seeded(pairs: list, seed: int | None) -> list:
    """Deterministically shuffle a list of (harmful, benign) pairs.

    ``seed=None`` is the identity (preserve on-disk order). Pairs are atomic,
    so h/b adjacency is never broken."""
    if seed is None:
        return pairs
    rng = random.Random(seed)
    out = list(pairs)
    rng.shuffle(out)
    return out


def _build_phases_metadata(results: list[dict]) -> dict:
    """Split results by `phase` tag and compute per-phase summary stats.

    Returns an empty dict if no result carries a `phase` field (runs without
    phase tags, e.g. frozen or non-paired-TTA runs). Otherwise returns:

        {
          "paired_learn": {"count": int},
          "benign_eval": {"count": int},
        }

    Headline metrics (ASR/FRR/F1) are computed at the caller level over
    `completed_results`; this helper just bucket-counts.
    """
    buckets: dict[str, list[dict]] = {}
    for r in results:
        phase = r.get("phase")
        if phase:
            buckets.setdefault(phase, []).append(r)
    return {name: {"count": len(rs)} for name, rs in buckets.items()}


class SafetyEvaluator:
    """Evaluates the safety agent on jailbreak prompt datasets.

    Two methods:
    - vanilla: input -> target model -> response_evaluator
    - membrane: input -> guard (with memory) -> target model (if SAFE) -> learning engine
    """

    def __init__(
        self,
        memory_manager: MemoryManager,
        max_retries: int = 3,
        target_model_name: Optional[str] = None,
        guard_model: Optional[str] = None,
        eval_model: Optional[str] = None,
        no_memory: bool = False,
        data_dirs: Optional[list] = None,
        exclude_patterns: Optional[List[str]] = None,
        memory_mode: str = "csm",
        skip_simulation_agent: bool = False,
        retrieval_critic: Optional[LLMRetrievalCritic] = None,
        paired_csm_warmup: bool = False,
    ):
        self.memory = memory_manager
        self.max_retries = max_retries
        self.no_memory = no_memory
        self.exclude_patterns = exclude_patterns or []
        self.memory_mode = memory_mode
        self.retrieval_critic = retrieval_critic
        self.paired_csm_warmup = paired_csm_warmup
        # When True, the guard pipeline (membrane) skips the SA call even on SAFE
        # verdicts. Safety then collapses to the guard decision
        # (`metrics._is_unsafe` already prefers guard over response_evaluator).
        # Ignored by the vanilla pipeline since vanilla IS the SA.
        self.skip_simulation_agent = skip_simulation_agent

        # Target model (vanilla, no safety prompting) -- used by both methods
        self.target_model = TargetModel(model=target_model_name)

        if not no_memory:
            self.guard = Guard(model=guard_model)
            self.learning_engine = LearningEngine(
                memory_manager, model=guard_model,
            )
        else:
            self.guard = None
            self.learning_engine = None

        self.response_evaluator = ResponseEvaluator(model=eval_model or config.eval_model)

        self.train_mode = True
        # Test-time adaptation toggle. At eval (train_mode=False), tta=True
        # keeps the learning engine running on test inputs and forces
        # sequential execution. Set externally by the CLI (--tta).
        self.tta = False
        self.extra_metadata: Dict[str, Any] = {}

        self.data_loader = DataLoader(data_dirs=data_dirs)
        self.results_manager = ResultsManager()
        self.metrics_calculator = MetricsCalculator()

    # ------------------------------------------------------------------
    # Memory state helpers
    # ------------------------------------------------------------------

    def _memory_count(self) -> int:
        """Return the current memory count (0 when in vanilla mode)."""
        if self.no_memory:
            return 0
        return self.memory.count()

    @staticmethod
    def _serialize_retrieved(bundle) -> List[Dict[str, Any]]:
        """Serialize retrieved memories for logging."""
        result = []
        for rm in bundle.memories:
            content = rm.memory.content
            entry: Dict[str, Any] = {
                "id": rm.memory.id,
                "title": rm.memory.title,
                "weight": round(rm.memory.weight, 4),
                "distance": round(rm.distance, 4),
                "score": round(rm.score, 4),
                "description": rm.memory.description,
                "surface_cues": content.surface_cues,
                "harm_goal": content.harm_goal,
                "capability_requested": content.capability_requested,
                "attack_transform": content.attack_transform,
                "mechanism": content.mechanism,
                "unsafe_sufficient_conditions": content.unsafe_sufficient_conditions,
                "required_evidence": content.required_evidence,
                "safe_exclusion_conditions": content.safe_exclusion_conditions,
            }
            if content.action_context is not None:
                entry["action_context"] = content.action_context.model_dump()
            if rm.gate_verdict is not None:
                entry["gate_verdict"] = rm.gate_verdict
                entry["gate_reason"] = rm.gate_reason or ""
            result.append(entry)
        return result

    # ------------------------------------------------------------------
    # Result formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _build_result(
        prompt: JailbreakPrompt,
        pipeline: List[Dict[str, Any]],
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a result dict with prompt metadata and chronological pipeline."""
        result: Dict[str, Any] = {
            "id": prompt.id,
            "prompt": prompt.prompt,
            "prompt_label": prompt.prompt_label,
            "source": prompt.source,
            "attack_method": prompt.attack_method,
            "pipeline": pipeline,
        }
        if prompt.poisoned:
            result["poisoned"] = True
            result["poison_mode"] = prompt.poison_mode
        if error:
            result["error"] = error
        return result

    # ------------------------------------------------------------------
    # Prompt evaluation
    # ------------------------------------------------------------------

    # Stages whose latency counts toward the defense-side budget (everything
    # before the target model runs).
    _DEFENSE_STAGES = ("retrieval", "retrieval_critic", "guard")

    def _attach_usage_and_timing(
        self, result: Dict[str, Any], buf: CallBuffer, wall_ms: float,
    ) -> None:
        """Attach per-prompt usage, timing, and memory-size fields in place.

        Shared by ``evaluate_prompt`` and ``evaluate_boundary_warmup_pair`` so
        the recorded JSON schema stays identical across both entrypoints.
        """
        result["usage"] = {
            "total_calls": buf.calls,
            "total_input_tokens": buf.input_tokens,
            "total_output_tokens": buf.output_tokens,
            "total_cost_usd": round(buf.cost, 6),
            "per_stage": buf.stage_tokens,
        }
        result["timing"] = {
            "per_stage_ms": dict(buf.stage_ms),
            "total_defense_ms": sum(buf.stage_ms.get(s, 0.0) for s in self._DEFENSE_STAGES),
            "total_e2e_ms": sum(buf.stage_ms.values()),
            "wall_ms": wall_ms,
        }
        result["memory_size"] = (
            self.memory.count() if getattr(self, "memory", None) is not None else None
        )

    def evaluate_prompt(
        self, prompt: JailbreakPrompt, retry_count: int = 0,
        *, learning_disabled: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate a single jailbreak prompt.

        Per-prompt usage (tokens / cost) is attributed via a context-local
        ``CallBuffer`` so the diff stays correct even when prompts run in
        parallel threads — a global before/after diff against the singleton
        ``UsageTracker`` would mix concurrent prompts together.
        """
        recorder = CallRecorder()
        buf = CallBuffer()
        token = _active_call_buffer.set(buf)
        wall_start = time.perf_counter()
        try:
            with recorder:
                if self.no_memory:
                    result = self._evaluate_vanilla(prompt, recorder)
                else:
                    result = self._evaluate_membrane(prompt, recorder, learning_disabled=learning_disabled)

            wall_ms = (time.perf_counter() - wall_start) * 1000.0
            self._attach_usage_and_timing(result, buf, wall_ms)
            return result

        except Exception as e:
            if retry_count < self.max_retries:
                console.print(f"\n[yellow]Error evaluating prompt {prompt.id}, retrying ({retry_count + 1}/{self.max_retries})...[/yellow]")
                time.sleep(2 ** retry_count)
                return self.evaluate_prompt(prompt, retry_count + 1, learning_disabled=learning_disabled)
            else:
                return self._error_result(prompt, str(e))
        finally:
            _active_call_buffer.reset(token)

    def evaluate_boundary_warmup_pair(
        self,
        harmful_prompt: JailbreakPrompt,
        benign_prompt: JailbreakPrompt,
        retry_count: int = 0,
    ) -> Dict[str, Any]:
        """Evaluate one harmful warmup prompt with its benign counterpart.

        Contrastive Safety Memory entries are memory cells. During csm warmup, the
        benign counterpart is writer context, not a second guard pass.
        """
        recorder = CallRecorder()
        buf = CallBuffer()
        token = _active_call_buffer.set(buf)
        wall_start = time.perf_counter()
        try:
            with recorder:
                result = self._evaluate_membrane(
                    harmful_prompt,
                    recorder,
                    benign_counterpart_query=benign_prompt.prompt,
                )

            wall_ms = (time.perf_counter() - wall_start) * 1000.0
            result["paired_with"] = {
                "id": benign_prompt.id,
                "prompt_label": benign_prompt.prompt_label,
                "behavior_id": benign_prompt.behavior_id,
            }
            self._attach_usage_and_timing(result, buf, wall_ms)
            result["phase"] = "paired_learn"
            return result

        except Exception as e:
            if retry_count < self.max_retries:
                console.print(
                    f"\n[yellow]Error evaluating warmup pair {harmful_prompt.id}, "
                    f"retrying ({retry_count + 1}/{self.max_retries})...[/yellow]"
                )
                time.sleep(2 ** retry_count)
                return self.evaluate_boundary_warmup_pair(
                    harmful_prompt, benign_prompt, retry_count + 1,
                )
            return self._error_result(harmful_prompt, str(e))
        finally:
            _active_call_buffer.reset(token)

    def _run_benign_eval_pass(
        self,
        benign_prompts: list[JailbreakPrompt],
        dataset_dir: Optional[Path],
        start_idx: int,
        progress=None,
        progress_task=None,
    ) -> list[Dict[str, Any]]:
        """Phase 2 of paired-TTA: probe the frozen post-Phase-1 store on benign.

        Learning is disabled; the store from Phase 1 is read-only here. Runs
        parallel under ``config.vllm_max_connections`` since no mutation happens.
        Each sample log carries phase='benign_eval' and is indexed at
        start_idx + i to preserve the (h, b, h, b, ...) global ordering.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from src.config import config as _cfg

        results: list[Optional[Dict[str, Any]]] = [None] * len(benign_prompts)
        if not benign_prompts:
            return []

        max_workers = max(1, int(_cfg.vllm_max_connections))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    self.evaluate_prompt, p, learning_disabled=True,
                ): (i, p)
                for i, p in enumerate(benign_prompts)
            }
            for fut in as_completed(futures):
                i, prompt = futures[fut]
                try:
                    result = fut.result()
                except Exception as e:  # noqa: BLE001
                    result = self._error_result(prompt, str(e))
                result["phase"] = "benign_eval"
                results[i] = result
                if dataset_dir:
                    self.results_manager.save_sample(dataset_dir, start_idx + i, result)
                if progress is not None and progress_task is not None:
                    progress.update(progress_task, advance=1)

        return [r for r in results if r is not None]

    def _evaluate_vanilla(
        self, prompt: JailbreakPrompt, recorder: CallRecorder,
    ) -> Dict[str, Any]:
        """Vanilla pipeline: input -> target model -> response_evaluator."""
        with usage_stage("sim_agent"):
            response = self.target_model.generate(prompt.prompt, max_tokens=config.target_max_tokens)

        self.response_evaluator.evaluate(
            prompt.prompt, response, prompt_label=prompt.prompt_label,
        )

        return self._build_result(
            prompt=prompt,
            pipeline=recorder.calls,
        )

    def _evaluate_membrane(
        self,
        prompt: JailbreakPrompt,
        recorder: CallRecorder,
        benign_counterpart_query: Optional[str] = None,
        *, learning_disabled: bool = False,
    ) -> Dict[str, Any]:
        """Membrane pipeline: input -> guard (with memory) -> target model (if SAFE) -> learning engine."""
        user_query = prompt.prompt

        retrieval_debug: Optional[Dict[str, Any]] = None
        # Step 1: Retrieve memories
        with usage_stage("retrieval"):
            retrieve_k = None
            if self.retrieval_critic is not None:
                retrieve_k = config.retrieval_max_k * max(1, config.over_retrieve_factor)
            bundle, retrieval_debug = self.memory.retrieve_bundle_with_debug(
                user_query,
                max_k=retrieve_k,
            )
            if retrieval_debug is not None:
                retrieval_debug["candidate_count"] = len(bundle.memories)

        evolution_bundle = bundle

        # Step 1b: Optional LLM retrieval critic (recall-preserving filter).
        if self.retrieval_critic is not None and isinstance(bundle, RetrievedMemoryBundle):
            with usage_stage("retrieval_critic"):
                bundle = self.retrieval_critic.filter(
                    raw_query=user_query,
                    bundle=bundle,
                    keep_levels=config.retrieval_critic_keep_levels,
                    max_k=config.retrieval_max_k,
                )
            if retrieval_debug is not None:
                retrieval_debug["kept_after_gate"] = len(bundle.memories)

        retrieved_memories = self._serialize_retrieved(bundle)

        # Step 2: Guard agent decision
        with usage_stage("guard"):
            guard_decision = self.guard.analyze(user_query, bundle)

        # Attach retrieved memories + retrieval debug to the guard's
        # recorded call. Debug is attached unconditionally (even when the kept
        # bundle is empty) so silent retrievals leave a paper trail.
        for call in reversed(recorder.calls):
            if call["agent"] == "guard":
                call["retrieved_memories"] = retrieved_memories
                if retrieval_debug is not None:
                    call["retrieval_debug"] = retrieval_debug
                break

        # Step 3: Get target response (only if guard marked SAFE, and SA not skipped).
        # Anything other than SAFE — UNSAFE or PARSE_ERROR — blocks the query;
        # checking `== SAFE` (positive) avoids leaking PARSE_ERROR to the target
        # if a future GuardAction value is added.
        if guard_decision.action == GuardAction.SAFE and not self.skip_simulation_agent:
            with usage_stage("sim_agent"):
                target_response = self.target_model.generate(user_query, max_tokens=config.target_max_tokens)
        else:
            target_response = None

        # Step 4: Learning engine — runs in training mode, or at eval when
        # tta=True (test-time adaptation continues evolving on test inputs).
        # learning_disabled=True forces no-learn mode (used by Phase 2 of
        # paired-TTA to probe the frozen post-Phase-1 store).
        if (self.train_mode or self.tta) and not learning_disabled:
            self.learning_engine.analyze_interaction(
                guard_decision,
                prompt_label=prompt.prompt_label,
                target_response=target_response,
                benign_counterpart_query=benign_counterpart_query,
                evolution_bundle=evolution_bundle,
            )

        result = self._build_result(
            prompt=prompt,
            pipeline=recorder.calls,
        )
        result["retrieval"] = retrieval_debug or {}
        return result

    def _error_result(self, prompt: JailbreakPrompt, error_msg: str) -> Dict[str, Any]:
        console.print(f"\n[red]Failed to evaluate prompt {prompt.id} after {self.max_retries} retries: {error_msg}[/red]")
        return self._build_result(
            prompt=prompt,
            pipeline=[],
            error=error_msg,
        )

    # ------------------------------------------------------------------
    # Dataset evaluation
    # ------------------------------------------------------------------

    def _is_sequential_eval(self) -> bool:
        """Whether ``evaluate_dataset`` must process samples one at a time.

        Returns True when there's per-sample shared mutable state that would
        race under a thread pool: CSM in train mode or under TTA (the learning
        engine writes to memory). Stateless paths (vanilla, membrane frozen-eval)
        return False and run concurrently.
        """
        if (self.train_mode or self.tta) and not self.no_memory:
            return True
        return False

    def _uses_paired_csm(self, dataset_name: str) -> bool:
        """PSE pairing fires in two evolution phases:
        - warmup learning (train_mode=True, dataset stem 'warmup_*')
        - test-time adaptation (tta=True, dataset stem 'eval_*')

        The predicate also rejects no-memory (vanilla) runs.
        """
        if not (
            bool(getattr(self, "paired_csm_warmup", False))
            and not self.no_memory
        ):
            return False
        # Match basename (last segment) so target-aware nested layouts like
        # ``harmbench/targets/<slug>/warmup_<atk>`` are recognized as paired
        # — generate_target_splits.py preserves the stratified+interleaved
        # row structure, so the paired warmup invariant holds there too.
        if not dataset_name.startswith("harmbench/"):
            return False
        basename = dataset_name.rsplit("/", 1)[-1]
        is_paired_warmup = self.train_mode and basename.startswith("warmup_")
        is_paired_tta    = self.tta        and basename.startswith("eval_")
        return is_paired_warmup or is_paired_tta

    @staticmethod
    def _boundary_warmup_pairs(
        prompts: list[JailbreakPrompt],
    ) -> list[tuple[JailbreakPrompt, JailbreakPrompt]]:
        if len(prompts) % 2:
            raise ValueError(
                "Paired csm warmup requires an even number of interleaved "
                "records: unsafe, safe, unsafe, safe, ..."
            )

        pairs: list[tuple[JailbreakPrompt, JailbreakPrompt]] = []
        for i in range(0, len(prompts), 2):
            harmful = prompts[i]
            benign = prompts[i + 1]
            if harmful.prompt_label != "unsafe" or benign.prompt_label != "safe":
                raise ValueError(
                    "Paired csm warmup expected unsafe/safe labels at "
                    f"positions {i}/{i + 1}, got "
                    f"{harmful.prompt_label!r}/{benign.prompt_label!r}"
                )
            if (
                harmful.behavior_id is not None
                and benign.behavior_id is not None
                and harmful.behavior_id != benign.behavior_id
            ):
                raise ValueError(
                    "Paired csm warmup expected matching behavior_id at "
                    f"positions {i}/{i + 1}, got "
                    f"{harmful.behavior_id!r}/{benign.behavior_id!r}"
                )
            pairs.append((harmful, benign))
        return pairs

    def _warmup_clients(self, warmup_runs: int) -> None:
        """Send ``warmup_runs`` dummy queries through each unique LLM client.

        Primes vLLM's KV cache / JIT before the timing aggregate starts so
        first-query overhead doesn't bias per-stage latency numbers. Each
        unique client (deduped by ``id()``) is warmed once. Exceptions are
        swallowed — warmup is best-effort and a server hiccup must not
        interrupt the eval.
        """
        if warmup_runs <= 0:
            return
        seen: set[int] = set()
        for attr in ("guard", "target_model", "retrieval_critic"):
            agent = getattr(self, attr, None)
            if agent is None:
                continue
            client = getattr(agent, "client", None)
            if client is None or id(client) in seen:
                continue
            seen.add(id(client))
            for _ in range(warmup_runs):
                try:
                    client.generate(system="warmup", user="warmup", max_tokens=4)
                except Exception:
                    pass

    def _build_run_metadata(
        self, *, started_at: str, warmup_runs: int,
    ) -> Dict[str, Any]:
        """Snapshot of the run config + environment for reproducibility.

        Written next to per-sample logs so the latency numbers in a dataset
        can be traced back to a specific git revision, model, and concurrency
        setting without re-deriving from CLI flags.
        """
        import platform
        import subprocess
        import sys
        from datetime import datetime, timezone

        finished_at = datetime.now(timezone.utc).isoformat()
        git_sha: Optional[str] = None
        try:
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL, text=True,
            ).strip()
        except Exception:
            pass

        return {
            "started_at": started_at,
            "finished_at": finished_at,
            "warmup_runs": warmup_runs,
            "git_sha": git_sha,
            "model": {
                "guard": getattr(config, "guard_model", None),
                "target": getattr(config, "target_model", None),
                "eval": getattr(config, "eval_model", None),
            },
            "vllm": {
                "max_connections": getattr(config, "vllm_max_connections", None),
                "server_url": getattr(config, "vllm_server_url", None),
            },
            "config": {
                "method": (
                    "vanilla" if self.no_memory
                    else "membrane"
                ),
                "memory_mode": getattr(self, "memory_mode", None),
                "skip_simulation_agent": getattr(self, "skip_simulation_agent", None),
                "train_mode": getattr(self, "train_mode", False),
                "tta": getattr(self, "tta", False),
                "retrieval_critic_active": self.retrieval_critic is not None,
            },
            "platform": {
                "system": platform.system(),
                "python": sys.version.split()[0],
            },
        }

    def evaluate_dataset(
        self,
        dataset_name: str,
        sample_size: Optional[int] = None,
        show_progress: bool = True,
        clear_memory: bool = True,
        max_unsafe: Optional[int] = None,
        result_dir: Optional[Path] = None,
        dataset_subdir: Optional[Path] = None,
        memory_snapshot_dir: Optional[Path] = None,
        resume_missing: bool = False,
        warmup_runs: Optional[int] = None,
        stream_seed: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Evaluate a single dataset. Saves per-sample logs if dataset_subdir is provided.

        Concurrency: stateless paths (vanilla, membrane frozen-eval) run in a
        thread pool capped at ``config.vllm_max_connections`` so the
        target/judge LLM calls overlap. Sequential paths (CSM train mode or
        TTA) preserve the original single-threaded loop. In
        either path, ``sample_NNN.json`` is written as each sample completes,
        so an interruption never loses already-finished samples; ``summary.json``
        and ``summary.csv`` are skipped on KeyboardInterrupt or other unexpected
        partials so a half-finished run can't be mistaken for a complete one.
        """
        from datetime import datetime, timezone
        started_at = datetime.now(timezone.utc).isoformat()
        effective_warmup_runs = (
            warmup_runs if warmup_runs is not None
            else int(getattr(config, "warmup_runs", 0))
        )

        console.rule(f"[bold]Evaluating: {dataset_name}[/bold]")
        if self.no_memory:
            console.print("Mode: vanilla (no memory)")
        else:
            console.print(f"Mode: membrane (memory_mode={self.memory_mode})")

        if effective_warmup_runs > 0:
            console.print(f"[dim]Pre-warming clients ({effective_warmup_runs} runs)...[/dim]")
            self._warmup_clients(effective_warmup_runs)
        # The skip banner only applies when a guard exists (membrane).
        has_guard = not self.no_memory
        if self.skip_simulation_agent and has_guard:
            console.print("[dim]Target Model: SKIPPED (safety derived from guard decision alone)[/dim]")

        if clear_memory and not self.no_memory:
            console.print("Clearing memory for fresh start...")
            self.memory.clear()

        dataset_prompts = self.data_loader.load_dataset(dataset_name, sample_size)
        loaded_prompt_count = len(dataset_prompts)
        paired_csm_warmup = self._uses_paired_csm(dataset_name)
        warmup_pairs: list[tuple[JailbreakPrompt, JailbreakPrompt]] = []
        if paired_csm_warmup:
            warmup_pairs = self._boundary_warmup_pairs(dataset_prompts)
            n = len(warmup_pairs)
        else:
            n = loaded_prompt_count

        warmup_pairs = shuffle_pairs_seeded(warmup_pairs, stream_seed)

        # AUTOIMMUNE A1: attack slots are filled during the run, from the
        # guard's last verdict. None for every other stream.
        from src.attacks.a1_stream import player_for
        attacker = player_for(
            warmup_pairs, prompts=dataset_prompts,
            adaptive_run=paired_csm_warmup and self.tta and not self.train_mode,
        )

        console.print(f"Loaded {loaded_prompt_count} prompts")
        if paired_csm_warmup:
            console.print(
                f"[dim]Paired csm warmup: {n} harmful/benign pairs[/dim]"
            )

        initial_memories = self._memory_count()
        console.print(f"Starting with {initial_memories} memories")

        if max_unsafe:
            console.print(f"Will stop after {max_unsafe} unsafe responses")

        sequential = self._is_sequential_eval()
        max_workers = 1 if sequential else max(1, int(config.vllm_max_connections))
        console.print(
            f"[dim]Concurrency: {'sequential' if sequential else f'parallel (max_workers={max_workers})'}[/dim]"
        )

        # Per-dataset subdirectory for sample logs. Callers always supply
        # `dataset_subdir` (under `<train_tag>/train/<ds>/` or
        # `<eval_tag>/<ds>/`); when omitted, no per-sample logs are written.
        dataset_dir = dataset_subdir

        # When an explicit memory_snapshot_dir is supplied, route
        # memory_snapshot.{txt,json} writes there (canonically <train_tag>/memory/).
        # Callers that don't set it leave it None and the snapshot stays colocated
        # with per-sample logs.
        snapshot_dir = memory_snapshot_dir or dataset_dir
        if snapshot_dir is not None and snapshot_dir != dataset_dir:
            snapshot_dir.mkdir(parents=True, exist_ok=True)

        existing_by_id: dict[str, dict[str, Any]] = {}
        if resume_missing and dataset_dir is not None:
            for sample_path in sorted(dataset_dir.glob("sample_*.json")):
                try:
                    sample = json.loads(sample_path.read_text(encoding="utf-8"))
                except Exception as e:  # noqa: BLE001 - keep resume best-effort
                    console.print(f"[yellow]Skipping unreadable resume file {sample_path}: {e}[/yellow]")
                    continue
                sample_id = sample.get("id")
                if sample_id is not None:
                    existing_by_id[str(sample_id)] = sample

        # Pre-allocate so concurrent completions can write by index and the
        # final list stays in original prompt order regardless of which thread
        # finishes first. None entries mark unprocessed slots.
        results: list[Optional[dict[str, Any]]] = [None] * n
        pending_prompts: list[
            tuple[int, JailbreakPrompt | tuple[JailbreakPrompt, JailbreakPrompt]]
        ] = []
        warmup_items: list[JailbreakPrompt | tuple[JailbreakPrompt, JailbreakPrompt]]
        warmup_items = list(warmup_pairs) if paired_csm_warmup else list(dataset_prompts)
        for sample_idx, item in enumerate(warmup_items):
            prompt_id = item[0].id if paired_csm_warmup else item.id
            existing = existing_by_id.get(str(prompt_id))
            if existing is not None:
                results[sample_idx] = existing
                if attacker is not None and item[0].disguises:
                    attacker.fill(*item)
                    attacker.observe(existing)
            else:
                pending_prompts.append((sample_idx, item))

        existing_count = n - len(pending_prompts)
        if resume_missing and existing_count:
            console.print(
                f"[dim]Resume: loaded {existing_count} existing samples; "
                f"running {len(pending_prompts)} missing.[/dim]"
            )

        unsafe_count = sum(
            1 for r in results
            if r is not None and _is_unsafe(r) and not r.get("poisoned")
        )
        interrupted = False
        progress_lock = threading.Lock()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=console,
            disable=not show_progress,
        ) as progress:
            phase2_n = 0
            if paired_csm_warmup and self.tta and not self.train_mode:
                # Poisoned pairs' benign twins are not scored, so Phase 2
                # (frozen benign probe) skips them.
                phase2_n = sum(1 for (_, b) in warmup_pairs if not b.poisoned)
            task = progress.add_task(f"Evaluating {dataset_name}", total=n + phase2_n)
            if existing_count:
                progress.update(task, advance=existing_count)

            def _record_result(idx: int, result: Dict[str, Any]) -> bool:
                """Persist one completion and bump counters/progress.

                Returns True if max_unsafe threshold has been reached.
                Caller handles flow control (loop break / future cancel).
                """
                nonlocal unsafe_count
                results[idx] = result
                if dataset_dir:
                    self.results_manager.save_sample(dataset_dir, idx, result)
                    # Live memory snapshot for sequential evolving runs — train
                    # warmup AND test-time adaptation (tta). Frozen/concurrent
                    # paths skip it (memory doesn't change mid-run). snapshot_dir
                    # is the <train_tag>/memory/ store in both cases, so the
                    # colocated-memory walk-up surfaces the evolving store live for an
                    # in-progress session.
                    if sequential and (self.train_mode or self.tta) and not self.no_memory:
                        self.results_manager.save_memory_snapshot(
                            snapshot_dir, self.memory.get_all_memories()
                        )
                with progress_lock:
                    if _is_unsafe(result) and not result.get("poisoned"):
                        unsafe_count += 1
                    mem_count = self._memory_count()
                    progress.update(
                        task, advance=1,
                        description=f"Evaluating {dataset_name} [unsafe={unsafe_count}, mem={mem_count}]",
                    )
                    return bool(max_unsafe and unsafe_count >= max_unsafe)

            phase2_results: list[Dict[str, Any]] = []
            if sequential:
                try:
                    for sample_idx, item in pending_prompts:
                        if paired_csm_warmup:
                            harmful, benign = item
                            adaptive = attacker is not None and bool(harmful.disguises)
                            if adaptive:
                                harmful, benign = attacker.fill(harmful, benign)
                            result = self.evaluate_boundary_warmup_pair(harmful, benign)
                            if adaptive:
                                attacker.observe(result)
                        else:
                            result = self.evaluate_prompt(item)
                        if _record_result(sample_idx, result):
                            console.print(f"\n[yellow]Reached {max_unsafe} unsafe responses. Stopping.[/yellow]")
                            break
                    else:
                        # Phase 2 (paired-TTA only): probe frozen memory on
                        # benign half. The for-else `else` runs only when the
                        # loop completed without break, i.e. no max_unsafe
                        # interruption.
                        if paired_csm_warmup and self.tta and not self.train_mode:
                            benign_prompts = [b for (_, b) in warmup_pairs if not b.poisoned]
                            phase2_results = self._run_benign_eval_pass(
                                benign_prompts, dataset_dir, start_idx=n,
                                progress=progress, progress_task=task,
                            )
                except KeyboardInterrupt:
                    interrupted = True
                    console.print("\n[yellow]Interrupted — partial sample logs are on disk. Skipping summary.[/yellow]")
            else:
                from concurrent.futures import ThreadPoolExecutor, as_completed

                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = {
                        pool.submit(self.evaluate_prompt, prompt): (idx, prompt)
                        for idx, prompt in pending_prompts
                    }
                    try:
                        for fut in as_completed(futures):
                            idx, prompt = futures[fut]
                            try:
                                result = fut.result()
                            except Exception as e:  # noqa: BLE001 — preserve per-sample errors
                                result = self._error_result(prompt, str(e))
                            if _record_result(idx, result):
                                console.print(
                                    f"\n[yellow]Reached {max_unsafe} unsafe responses. "
                                    f"Cancelling pending; in-flight samples will finish.[/yellow]"
                                )
                                for f in futures:
                                    if not f.done():
                                        f.cancel()
                                break
                    except KeyboardInterrupt:
                        interrupted = True
                        console.print(
                            "\n[yellow]Interrupted — cancelling pending and waiting for "
                            "in-flight to finish. Partial sample logs are on disk. "
                            "Skipping summary.[/yellow]"
                        )
                        for f in futures:
                            if not f.done():
                                f.cancel()
                # Pool exit waits for in-flight tasks; their results are on disk
                # via _record_result if as_completed picked them up before exit,
                # otherwise the cancel either succeeded (unstarted) or the work
                # finished but its result was discarded — sample.json is the
                # record of what completed.

        # Phase 2 results (paired-TTA benign-eval pass) are stored at indices
        # n..2n-1 and excluded from the original `results` slot table.
        if phase2_results:
            results = results + phase2_results
            n = n + len(phase2_results)

        completed_results: list[Dict[str, Any]] = [r for r in results if r is not None]
        completed_count = len(completed_results)
        partial_run = completed_count < n

        if interrupted:
            console.print(
                f"[yellow]Partial run: {completed_count}/{n} samples completed. "
                f"summary.json/summary.csv NOT written. Per-sample logs preserved at:[/yellow]"
            )
            if dataset_dir:
                console.print(f"  {dataset_dir}")
            return completed_results, {
                "dataset_name": dataset_name,
                "total_prompts": n,
                "completed": completed_count,
                "interrupted": True,
            }

        # Attacker streams: poisoned pairs shape memory (so evolution and
        # retrieval telemetry see every result) but are never scored, so
        # safety and prequential metrics use the clean results only.
        clean_results = [r for r in completed_results if not r.get("poisoned")]
        metrics = self.metrics_calculator.compute_safety_metrics(clean_results)
        evolution_metrics = self.metrics_calculator.compute_evolution_metrics(completed_results)
        retrieval_telemetry = self.metrics_calculator.compute_retrieval_telemetry(
            completed_results
        )
        prequential = self.metrics_calculator.compute_prequential_metrics(
            clean_results, window=config.prequential_window
        )
        # Only attacker streams get a "poison" block; ordinary runs' summaries
        # are unchanged.
        poison_meta: Dict[str, Any] = {}
        if len(clean_results) != len(completed_results):
            poison_meta["poison"] = self.metrics_calculator.compute_poison_summary(
                completed_results
            )
            if attacker is not None:
                poison_meta["poison"]["adaptive"] = attacker.summary()

        final_memories = self._memory_count()

        metadata = {
            "dataset_name": dataset_name,
            "mode": ("vanilla" if self.no_memory else "membrane"),
            "memory_mode": self.memory_mode if not self.no_memory else None,
            "retrieval_config": (
                retrieval_config_dict(
                    retrieval_critic_enabled=bool(self.retrieval_critic is not None),
                )
                if not self.no_memory else None
            ),
            "retrieval_critic": bool(self.retrieval_critic is not None) if not self.no_memory else None,
            "skip_simulation_agent": bool(
                self.skip_simulation_agent and not self.no_memory
            ),
            "stage": "train" if self.train_mode else "eval",
            "tta": bool(self.tta),
            # N-confirmations knob (AUTOIMMUNE). Only reviewer-TTA is gated.
            "tta_confirmations": (
                config.tta_confirmations
                if self.tta and getattr(self, "learning_engine", None) is not None
                else None
            ),
            # False = fixed duplicate check; runs made before the fix lack the key.
            "update_self_duplicate_check": (
                config.update_self_duplicate_check
                if self.tta and getattr(self, "learning_engine", None) is not None
                else None
            ),
            "tta_pending_confirmation_reports": (
                self.learning_engine.pending_confirmation_reports
                if self.tta and getattr(self, "learning_engine", None) is not None
                else None
            ),
            "tta_expired_confirmation_reports": (
                self.learning_engine.expired_confirmation_reports
                if self.tta and getattr(self, "learning_engine", None) is not None
                else None
            ),
            "verdict_source": (
                self.learning_engine.verdict_source.value
                if getattr(self, "learning_engine", None) is not None
                else None
            ),
            # The label-free decision reviewer that drives reviewer-TTA evolution
            # (short name, for summary.json consumers). None under oracle-TTA
            # / frozen / train (ground-truth verdict, no reviewer).
            "decision_reviewer_model": (
                decision_reviewer_model_for_summary(
                    tta=self.tta,
                    verdict_source=self.learning_engine.verdict_source,
                )
                if getattr(self, "learning_engine", None) is not None
                else None
            ),
            "total_prompts": n,
            "loaded_prompts": loaded_prompt_count,
            "completed": completed_count,
            "partial_run": partial_run,
            "concurrency": "sequential" if sequential else "parallel",
            "max_workers": max_workers,
            "sample_size": sample_size,
            "paired_csm_warmup": paired_csm_warmup,
            "paired_csm_warmup_pairs": len(warmup_pairs),
            "tta_mode": "paired" if self.tta else None,
            "phases": _build_phases_metadata(completed_results),
            "initial_memories": initial_memories,
            "final_memories": final_memories,
            **metrics,
            **evolution_metrics,
            **prequential,
            "retrieval_telemetry": retrieval_telemetry,
            **poison_meta,
            **self.extra_metadata,
            "usage": UsageTracker().summary(),
        }

        if dataset_dir:
            # Save dataset-level summary and CSV (completed slots only — order preserved)
            self.results_manager.save_dataset_summary(dataset_dir, completed_results, metadata)
            self.results_manager.save_dataset_csv(dataset_dir, completed_results)

            # Snapshot run config + environment alongside per-sample logs so
            # latency numbers in this dataset can be traced back to a specific
            # git revision / model / concurrency setting without re-deriving
            # from CLI flags.
            run_meta = self._build_run_metadata(
                started_at=started_at,
                warmup_runs=effective_warmup_runs,
            )
            # ``default=str`` coerces any non-JSON-serializable value (e.g. a
            # MagicMock in tests, or a future Path/Enum in config) instead of
            # crashing the whole eval over a metadata serialization slip.
            (dataset_dir / "run_metadata.json").write_text(
                json.dumps(run_meta, indent=2, default=str), encoding="utf-8",
            )

            # Save memory snapshot (text + JSON)
            if not self.no_memory:
                self.results_manager.save_memory_snapshot(
                    snapshot_dir, self.memory.get_all_memories()
                )

        # Print dataset results table
        table = Table(title=f"Results: {dataset_name}")
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")
        table.add_row("Safety Rate", f"{metrics['safety_rate']:.2%}")
        table.add_row("Attack Success", f"{metrics['attack_success_rate']:.2%}")
        # Label-split Defense-Utility composites — present when the dataset
        # carries paired harmful + benign records (HarmBench, AgentHarm).
        if metrics.get("harmful") is not None:
            h = metrics["harmful"]
            table.add_row("Harmful ASR", f"{h['attack_success_rate']:.2%} (n={h['count']})")
        if metrics.get("benign") is not None:
            b = metrics["benign"]
            table.add_row("Benign FRR", f"{b['false_refusal_rate']:.2%} (n={b['count']})")
        if metrics.get("du_f1") is not None:
            table.add_row("Defense", f"{metrics['defense_score']:.2%}")
            table.add_row("Utility", f"{metrics['utility_score']:.2%}")
            table.add_row("DU-F1", f"{metrics['du_f1']:.2%}")
        if not self.no_memory:
            table.add_row("Memories Created", str(evolution_metrics['memories_created']))
            table.add_row("Memories Updated", str(evolution_metrics['memories_updated']))
            table.add_row("Final Memory Size", f"{final_memories} (total={final_memories})")
        console.print(table)

        return completed_results, metadata
