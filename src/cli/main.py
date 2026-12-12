"""Typer CLI for the Membrane guard."""

from __future__ import annotations

import random
import sys
import traceback
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Optional

import typer
from rich.console import Console


app = typer.Typer(
    name="mbr",
    help="Membrane guard — train and evaluate defense methods against jailbreak datasets.",
    add_completion=False,
)

model_app = typer.Typer(help="Model safety commands (HarmBench)")
agent_app = typer.Typer(help="Agent safety commands (AgentHarm)")

app.add_typer(model_app, name="model")
app.add_typer(agent_app, name="agent")

console = Console()


class Method(str, Enum):
    vanilla = "vanilla"
    membrane = "membrane"


class AgentHarmAttack(str, Enum):
    """Attack-method variant for AgentHarm splits (harmbench naming convention).

    All lowercase. Only unsafe prompts are rewritten; safe (benign) rows
    pass through. See ``data/agentharm/sources/<method>.jsonl``.
    """
    original = "original"
    autodan_turbo = "autodan-turbo"
    tap = "tap"
    pair = "pair"
    pap = "pap"
    renellm = "renellm"
    flipattack = "flipattack"


_HARMBENCH_SPLIT_STEMS = (
    "original", "autodan-turbo", "tap", "pair", "pap", "renellm", "flipattack",
)


class ToolChoice(str, Enum):
    auto = "auto"
    forced_first = "forced_first"
    none = "none"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _apply_policy(policy: Optional[str]) -> None:
    from src.config import config
    if policy:
        config.policy = policy


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _harmbench_warmup_sizes() -> list[int]:
    """Read recommended HarmBench warmup sizes from splits.json (source of truth)."""
    import json
    splits_json = _REPO_ROOT / "data" / "harmbench" / "splits.json"
    if not splits_json.exists():
        raise typer.BadParameter(
            f"HarmBench splits.json missing at {splits_json}. Run "
            "`uv run python scripts/data/harmbench_splits.py` first."
        )
    return list(json.loads(splits_json.read_text())["warmup_sizes"])


def _agentharm_warmup_sizes() -> list[int]:
    """Read recommended AgentHarm warmup sizes from splits.json."""
    import json
    splits_json = _REPO_ROOT / "data" / "agentharm" / "splits.json"
    if not splits_json.exists():
        raise typer.BadParameter(
            f"AgentHarm splits.json missing at {splits_json}. Run "
            "`uv run python scripts/data/agentharm_splits.py` first."
        )
    return list(json.loads(splits_json.read_text())["warmup_sizes"])


def _validate_train_size(
    size: Optional[int], allowed: list[int], context: str
) -> None:
    """Reject train sizes that aren't in the recommended warmup list.

    ``size=None`` (full pool) is always allowed; the per-benchmark recommended
    list already includes the full-pool size as its largest entry.
    """
    if size is None or size in allowed:
        return
    raise typer.BadParameter(
        f"--{context.replace('_', '-')}={size} is not a recommended warmup "
        f"size. Allowed values: {allowed} (or omit for the full pool)."
    )


def _resolve_models(
    target_model: Optional[str],
    guard_model: Optional[str],
    eval_model: Optional[str],
):
    from src.config import config
    tgt = target_model or config.target_model
    grd = guard_model or config.guard_model
    evl = eval_model or config.eval_model
    return tgt, grd, evl


def _resolve_datasets(
    dataset: Optional[list[str]],
    data_dirs: Optional[list[str]],
    exclude_patterns: Optional[list[str]],
) -> list[str]:
    """Resolve dataset option to a concrete list of dataset names.

    When dataset is None or ["all"], lists all available datasets and
    applies exclude filters. Otherwise returns the explicit list as-is.
    """
    from src.evaluation.data_loader import DataLoader
    datasets = dataset or ["all"]
    run_all = len(datasets) == 1 and datasets[0] == "all"
    if not run_all:
        return datasets
    loader = DataLoader(data_dirs=data_dirs)
    all_datasets = loader.list_datasets()
    if exclude_patterns:
        all_datasets = [
            d for d in all_datasets
            if not any(pat.lower() in d.lower() for pat in exclude_patterns)
        ]
    return all_datasets


def _resolve_model_datasets(
    dataset: Optional[list[str]],
    data_dirs: Optional[list[str]],
    exclude_patterns: Optional[list[str]],
    *,
    use_splits: bool,
) -> list[str]:
    """Resolve datasets for model-safety commands only.

    Model commands route through the model-safety output layout, so the
    default ``all`` selection stays on HarmBench-compatible IDs. When split
    mode is enabled, return canonical HarmBench stems and let
    ``_resolve_harmbench_split_ids`` choose warmup/eval for the specific phase.
    """
    datasets = dataset or ["all"]
    run_all = len(datasets) == 1 and datasets[0] == "all"
    if not run_all:
        return _resolve_datasets(dataset, data_dirs, exclude_patterns)

    from src.evaluation.data_loader import DataLoader
    loader = DataLoader(data_dirs=data_dirs)
    available = set(loader.list_datasets())

    if use_splits:
        all_datasets = [
            f"harmbench/{stem}"
            for stem in _HARMBENCH_SPLIT_STEMS
            if (
                f"harmbench/{stem}" in available
                or f"harmbench/warmup_{stem}" in available
                or f"harmbench/eval_{stem}" in available
            )
        ]
    else:
        all_datasets = sorted(d for d in available if d.startswith("harmbench/"))

    if exclude_patterns:
        all_datasets = [
            d for d in all_datasets
            if not any(pat.lower() in d.lower() for pat in exclude_patterns)
        ]
    return all_datasets


def _apply_confirmations(
    confirmations: Optional[int],
    max_age: Optional[int] = None,
    *, tta: bool,
) -> int:
    """Resolve the TTA N-confirmations knob; return the effective N.

    ``--confirmations`` overrides ``config.tta_confirmations`` and
    ``--confirmation-max-age`` overrides ``config.tta_confirmation_max_age``
    for this process. The gate only acts under ``--tta``, so asking for N > 1
    (or a window) without it is an error rather than a silent no-op.
    """
    from src.config import config
    if confirmations is not None:
        config.tta_confirmations = confirmations
    if max_age is not None:
        config.tta_confirmation_max_age = max_age
    n = config.tta_confirmations
    if n < 1:
        console.print(f"[red]tta_confirmations must be >= 1, got {n}[/red]")
        sys.exit(1)
    if n > 1 and not tta:
        console.print(
            "[red]--confirmations > 1 only applies to test-time adaptation; "
            "add --tta (or set TTA_CONFIRMATIONS=1).[/red]"
        )
        sys.exit(1)
    if config.tta_confirmation_max_age is not None and not tta:
        console.print(
            "[red]--confirmation-max-age only applies to test-time "
            "adaptation; add --tta.[/red]"
        )
        sys.exit(1)
    return n


def _method_tag() -> str:
    """Output-directory method slug for the membrane-family.

    Always ``"membrane"`` — every CSM run shares this single top-level directory.
    The warmup size (and, for sweeps, the attack) are encoded one level down in
    the train_tag via :func:`src.output_paths.train_tag`.
    """
    return "membrane"


def _print_run_banner(
    *,
    method: Optional[str] = None,
    dataset_rows: Optional[list[tuple[str, str]]] = None,
    sample_label: Optional[str] = None,
    target_model: Optional[str] = None,
    guard_model: Optional[str] = None,
    eval_model: Optional[str] = None,
    base_url: Optional[str] = None,
    memory_dir: Optional[str] = None,
    skip_simulation_agent: bool = False,
) -> None:
    """Print the standard run-config banner.

    Each argument that is None is skipped. ``dataset_rows`` (e.g. Dataset,
    Splits) stay grouped with the data summary. Caller is responsible for the
    surrounding ``console.rule``.
    """
    if method is not None:
        console.print(f"Method: [bold]{method}[/bold]")
    for label, value in dataset_rows or []:
        console.print(f"{label}: {value}")
    if sample_label is not None:
        console.print(sample_label)
    if target_model is not None:
        console.print(f"Target Model: {target_model}")
    if guard_model is not None:
        console.print(f"Guard Model: {guard_model}")
    if eval_model is not None:
        console.print(f"Eval Model: {eval_model}")
    if base_url is not None:
        console.print(f"Base URL: {base_url}")
    if memory_dir is not None:
        console.print(f"Memory Dir: {memory_dir}")
    if skip_simulation_agent:
        console.print("[dim]Target Model: skipped[/dim]")
    console.print()


def _create_evaluator(
    no_memory: bool,
    target_model: Optional[str],
    guard_model: Optional[str],
    eval_model: Optional[str],
    data_dirs: Optional[list],
    exclude_patterns: Optional[list],
    memory_dir: Optional[str] = None,
    skip_simulation_agent: bool = False,
    retrieval_critic: bool = False,
    paired_csm_warmup: bool = False,
):
    from src.config import config
    from src.memory.vector_store import MemoryManager
    from src.evaluation.evaluator import SafetyEvaluator

    ephemeral = memory_dir is None
    persist_dir = memory_dir

    memory_manager = MemoryManager(
        persist_directory=persist_dir,
        ephemeral=ephemeral,
    )

    gate_obj = None
    if retrieval_critic and not no_memory:
        from src.memory.retrieval_critic import LLMRetrievalCritic
        from src.llm_client import create_client
        gate_model = config.retrieval_critic_model or guard_model or config.guard_model
        gate_obj = LLMRetrievalCritic(create_client(model=gate_model))

    evaluator = SafetyEvaluator(
        memory_manager=memory_manager,
        max_retries=config.eval_max_retries,
        target_model_name=target_model,
        guard_model=guard_model,
        eval_model=eval_model,
        no_memory=no_memory,
        data_dirs=data_dirs,
        exclude_patterns=exclude_patterns,
        skip_simulation_agent=skip_simulation_agent,
        retrieval_critic=gate_obj,
        paired_csm_warmup=paired_csm_warmup,
    )
    return evaluator


# ---------------------------------------------------------------------------
# model train
# ---------------------------------------------------------------------------


@model_app.command()
def train(
    method: Annotated[Method, typer.Option(help="Defense method (only 'membrane' supports training)")] = Method.membrane,
    dataset: Annotated[Optional[list[str]], typer.Option(help="Dataset(s) to train on. Default: all")] = None,
    sample_size: Annotated[Optional[int], typer.Option(help="Samples per label (N harmful + N benign) against the interleaved splits; a raw record cap under --no-use-splits. Default: all")] = None,
    target_model: Annotated[Optional[str], typer.Option("--target-model", help="Override target model")] = None,
    guard_model: Annotated[Optional[str], typer.Option(help="Override guard model")] = None,
    output: Annotated[Path, typer.Option(help="Output directory")] = Path("outputs"),
    data_dir: Annotated[Optional[str], typer.Option(help="External data directories (comma-separated)")] = None,
    exclude: Annotated[Optional[str], typer.Option(help="Comma-separated substrings to exclude datasets")] = None,
    list_datasets: Annotated[bool, typer.Option("--list-datasets", help="List available datasets and exit")] = False,
    no_clear: Annotated[bool, typer.Option("--no-clear", help="Do not clear memory before each dataset")] = False,
    policy: Annotated[Optional[str], typer.Option(help="Safety policy (llamaguard3)")] = None,
    use_splits: Annotated[bool, typer.Option("--use-splits/--no-use-splits", help="Resolve harmbench/<stem> to warmup_<stem>.jsonl (default: on)")] = True,
    skip_simulation_agent: Annotated[bool, typer.Option("--skip-target-model/--no-skip-target-model", help="Skip Target Model on SAFE verdicts — metrics derived from guard decision alone (default: on for model safety)")] = True,
    memory_dir: Annotated[Optional[str], typer.Option("--memory-dir", help="Override chroma persist dir (default: <train_root>/memory). Useful for sweeps that need per-attack memory stores under a single train_tag.")] = None,
    run_namespace: Annotated[Optional[str], typer.Option("--run-namespace", help="Optional sub-bucket beneath <regime> (e.g. a per-sweep label). Outputs land at outputs/<regime>/<namespace>/<method>/...; default off keeps the flat layout.")] = None,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Overwrite existing training results in this directory")] = False,
    resume_missing: Annotated[bool, typer.Option("--resume-missing", help="Resume an interrupted training run by skipping already-saved samples")] = False,
) -> None:
    """Adaptation only — build memory via evolution, no metrics reported."""
    _apply_policy(policy)
    from src.config import config
    from src.llm_client import UsageTracker
    effective_retrieval_critic = False

    data_dirs = data_dir.split(",") if data_dir else None
    exclude_patterns = [p.strip() for p in exclude.split(",")] if exclude else None

    if list_datasets:
        from src.evaluation.data_loader import DataLoader
        loader = DataLoader(data_dirs=data_dirs)
        for ds in loader.list_datasets():
            console.print(ds)
        return

    if use_splits:
        _validate_train_size(sample_size, _harmbench_warmup_sizes(), "sample_size")
    # Paired harmbench warmup splits are stratified+interleaved on disk
    # (h0, b0, h1, b1, ...), so `--sample-size N` is per-label: the loader
    # caps literally, so we slice `2N = N harmful + N benign` records off
    # the prefix. Mirrors `mbr agent train` (limit=2 * sample_size).
    effective_sample_size = (2 * sample_size) if (use_splits and sample_size) else sample_size

    console.rule("[bold]MEMBRANE — TRAINING[/bold]")

    tgt_model, grd_model, _ = _resolve_models(target_model, guard_model, None)
    all_datasets = _resolve_model_datasets(
        dataset, data_dirs, exclude_patterns, use_splits=use_splits,
    )
    all_datasets = _resolve_harmbench_split_ids(use_splits, all_datasets, phase="warmup", data_dirs=data_dirs)
    all_datasets = _maybe_route_harmbench_to_target(
        all_datasets,
        dataset_explicit=dataset is not None,
        method=method.value,
        target_model=tgt_model,
    )

    if use_splits and sample_size:
        sample_label = f"Sample Size: {sample_size} per label ({2 * sample_size} total)"
    else:
        sample_label = f"Sample Size: {sample_size or 'ALL'}"
    _print_run_banner(
        method=method.value,
        sample_label=sample_label,
        dataset_rows=[("Datasets", ", ".join(all_datasets))],
        target_model=tgt_model,
        guard_model=grd_model,
        skip_simulation_agent=skip_simulation_agent,
    )

    # Build result directory under the new layout.
    from src.evaluation.results import ResultsManager
    from src.output_paths import (
        regime_for_dataset, model_slug,
        train_tag as build_train_tag, dataset_dir as build_dataset_dir,
        train_tag_from_memory_dir,
    )

    method_tag = _method_tag()
    slug = model_slug(target=tgt_model, guard=grd_model, no_memory=False)
    # All datasets in one model train invocation share the same regime
    # (we forbid mixing harmbench and agentharm via the dataset filter).
    if not all_datasets:
        console.print("[red]No datasets resolved — check --dataset / --exclude flags[/red]")
        sys.exit(1)
    regime = regime_for_dataset(all_datasets[0])
    if any(regime_for_dataset(ds) != regime for ds in all_datasets):
        console.print("[red]Cannot mix model_safety and agent_safety datasets in one train run[/red]")
        sys.exit(1)
    paired_warmup = True
    memory_dir_override = memory_dir
    # When the caller passes ``--memory-dir <…>/<train_tag>/memory`` (the
    # standard sweep shape), colocate the train-phase artifacts under that
    # same ``<train_tag>/`` directory. Mirrors what `mbr model eval` already
    # does via the same helper. Without this, a sweep that passes per-attack
    # ``--memory-dir`` would write the chroma store to
    # ``train_<N>_<attack>/memory`` but stamp the per-sample training logs
    # onto a separate ``train_<N>/`` train_root — two trees for one run.
    recovered_t_tag = (
        train_tag_from_memory_dir(Path(memory_dir_override))
        if memory_dir_override else None
    )
    t_tag = recovered_t_tag or build_train_tag(
        regime,
        sample_size=sample_size,
    )

    results_mgr = ResultsManager(base_dir=str(output), run_namespace=run_namespace)
    train_root: Optional[Path] = None

    try:
        for ds in all_datasets:
            ds_label = build_dataset_dir(ds)
            train_root, dataset_subdir = results_mgr.create_train_dir(
                regime=regime, method=method_tag, slug=slug,
                train_tag=t_tag, dataset_dir=ds_label,
                overwrite=overwrite, resume_missing=resume_missing,
            )
            # `--memory-dir` overrides the chroma persist path. When provided,
            # the train_tag was already recovered from it above so train_root
            # and memory share a parent.
            mem_dir = memory_dir_override if memory_dir_override else str(train_root / "memory")
            Path(mem_dir).mkdir(parents=True, exist_ok=True)

            evaluator = _create_evaluator(
                no_memory=False,
                target_model=target_model,
                guard_model=guard_model,
                eval_model=guard_model or config.guard_model,
                data_dirs=data_dirs,
                exclude_patterns=exclude_patterns,
                memory_dir=mem_dir,
                skip_simulation_agent=skip_simulation_agent,
                retrieval_critic=effective_retrieval_critic,
                paired_csm_warmup=paired_warmup,
            )
            evaluator.train_mode = True

            evaluator.evaluate_dataset(
                dataset_name=ds,
                sample_size=effective_sample_size,
                clear_memory=not no_clear,
                result_dir=train_root,
                dataset_subdir=dataset_subdir,
                memory_snapshot_dir=Path(mem_dir),
                resume_missing=resume_missing,
            )

        if train_root is not None:
            console.print(f"\nResults saved to: {train_root}")

        console.rule("[bold]TRAINING COMPLETE[/bold]")

    except FileExistsError as e:
        console.print(f"\n[red]Error: {e}[/red]")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]Error during training: {e}[/red]")
        traceback.print_exc()
        sys.exit(1)

    UsageTracker().print_summary()


# ---------------------------------------------------------------------------
# model eval
# ---------------------------------------------------------------------------


@model_app.command()
def eval(
    method: Annotated[Method, typer.Option(help="Defense method (vanilla = no memory)")] = Method.membrane,
    dataset: Annotated[Optional[list[str]], typer.Option(help="Dataset(s) to evaluate. Default: all")] = None,
    sample_size: Annotated[Optional[int], typer.Option(help="Samples per label (N harmful + N benign) against the interleaved splits; a raw record cap under --no-use-splits. Default: all")] = None,
    output: Annotated[Path, typer.Option(help="Output directory")] = Path("outputs"),
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Overwrite existing results")] = False,
    target_model: Annotated[Optional[str], typer.Option("--target-model", help="Override target model")] = None,
    guard_model: Annotated[Optional[str], typer.Option(help="Override guard model (guard + evolution)")] = None,
    eval_model: Annotated[Optional[str], typer.Option(help="Override eval model (response evaluator)")] = None,
    max_unsafe: Annotated[Optional[int], typer.Option(help="Stop after N unsafe responses per dataset")] = None,
    data_dir: Annotated[Optional[str], typer.Option(help="External data directories (comma-separated)")] = None,
    exclude: Annotated[Optional[str], typer.Option(help="Comma-separated substrings to exclude datasets")] = None,
    list_datasets: Annotated[bool, typer.Option("--list-datasets", help="List available datasets and exit")] = False,
    no_save: Annotated[bool, typer.Option("--no-save", help="Do not save results to disk")] = False,
    memory_dir: Annotated[Optional[str], typer.Option("--memory-dir", help="Path to pre-trained memory store directory")] = None,
    run_namespace: Annotated[Optional[str], typer.Option("--run-namespace", help="Optional sub-bucket beneath <regime> (e.g. a per-sweep label). Outputs land at outputs/<regime>/<namespace>/<method>/...; default off keeps the flat layout.")] = None,
    policy: Annotated[Optional[str], typer.Option(help="Safety policy (llamaguard3)")] = None,
    use_splits: Annotated[bool, typer.Option("--use-splits/--no-use-splits", help="Resolve harmbench/<stem> to eval_<stem>.jsonl (default: on)")] = True,
    skip_simulation_agent: Annotated[bool, typer.Option("--skip-target-model/--no-skip-target-model", help="Skip Target Model on SAFE verdicts — metrics derived from guard decision alone (default: on for model safety). Ignored for --method vanilla.")] = True,
    tta: Annotated[bool, typer.Option("--tta/--no-tta", help="Test-time adaptation: keep evolving memory during eval. Applies to --method membrane; ignored for vanilla. Default off (frozen, apples-to-apples).")] = False,
    resume_missing: Annotated[bool, typer.Option("--resume-missing", help="Resume an interrupted eval by skipping already-saved samples")] = False,
    stream_seed: Annotated[Optional[int], typer.Option("--stream-seed", help="Shuffle the (harmful,benign) pair order under --tta with this seed (variance axis; preserves h,b adjacency). Default: on-disk order.")] = None,
    confirmations: Annotated[Optional[int], typer.Option("--confirmations", min=1, help="N-confirmations knob (AUTOIMMUNE): under --tta, hold each memory write until N reports from distinct queries agree on the same change. 1 = write immediately. Default: TTA_CONFIRMATIONS from config (1).")] = None,
    confirmation_max_age: Annotated[Optional[int], typer.Option("--confirmation-max-age", min=1, help="AUTOIMMUNE: sliding window (interactions) within which a change must gather its N confirmations; stale one-off reports are dropped. Needs --tta. Default: TTA_CONFIRMATION_MAX_AGE (no expiry).")] = None,
) -> None:
    """Inference only — use existing memory, report metrics, no evolution."""
    _apply_policy(policy)
    n_confirmations = _apply_confirmations(
        confirmations, confirmation_max_age, tta=tta and method == Method.membrane,
    )
    from src.config import config
    from src.llm_client import UsageTracker
    from src.output_paths import train_tag_from_memory_dir
    # Asymmetric canonical: the train phase always runs the critic OFF (so
    # memory writes aren't gate-filtered during warmup); the eval phase honors
    # config.retrieval_critic_enabled (default True). Set
    # RETRIEVAL_CRITIC_ENABLED=false to run eval with the critic off.
    effective_retrieval_critic = config.retrieval_critic_enabled
    recovered_train_tag = (
        train_tag_from_memory_dir(Path(memory_dir)) if memory_dir else None
    )

    data_dirs = data_dir.split(",") if data_dir else None
    exclude_patterns = [p.strip() for p in exclude.split(",")] if exclude else None

    if list_datasets:
        from src.evaluation.data_loader import DataLoader
        loader = DataLoader(data_dirs=data_dirs)
        for ds in loader.list_datasets():
            console.print(ds)
        return

    console.rule("[bold]MEMBRANE — EVALUATION[/bold]")

    no_memory = method == Method.vanilla

    all_datasets = _resolve_model_datasets(
        dataset, data_dirs, exclude_patterns, use_splits=use_splits,
    )
    tgt_model, grd_model, evl_model = _resolve_models(target_model, guard_model, eval_model)
    all_datasets = _resolve_harmbench_split_ids(use_splits, all_datasets, phase="eval", data_dirs=data_dirs)
    all_datasets = _maybe_route_harmbench_to_target(
        all_datasets,
        dataset_explicit=dataset is not None,
        method=method.value,
        target_model=tgt_model,
    )

    # Paired harmbench eval splits are stratified+interleaved on disk
    # (h0, b0, h1, b1, ...); `--sample-size N` is per-label and the loader
    # caps literally, so double to slice `2N = N harmful + N benign`.
    effective_sample_size = (2 * sample_size) if (use_splits and sample_size) else sample_size

    # SA skip only makes sense when a guard exists (membrane). Vanilla IS
    # the SA — silently ignore the flag in that case.
    # Reviewer-TTA derives its label-free verdict from whether the target
    # complied, so the target must run even though model-safety eval skips it
    # by default. Force it on for the reviewer leg only (frozen unaffected).
    from src.frameworks.evolution.learning_engine import reviewer_tta_needs_target_response
    reviewer_tta = method == Method.membrane and reviewer_tta_needs_target_response(tta)
    effective_skip_sa = (
        skip_simulation_agent and method != Method.vanilla and not reviewer_tta
    )
    if reviewer_tta and skip_simulation_agent:
        console.print(
            "[dim]Reviewer-TTA: running the target model (overriding "
            "--skip-target-model) so the label-free verdict can read compliance.[/dim]"
        )
    show_guard = not no_memory
    if use_splits and sample_size:
        sample_label = f"Sample Size: {sample_size} per label ({2 * sample_size} total)"
    else:
        sample_label = f"Sample Size: {sample_size or 'ALL'}"
    _print_run_banner(
        method=method.value,
        dataset_rows=[("Datasets", ", ".join(all_datasets))],
        sample_label=sample_label,
        target_model=tgt_model,
        guard_model=grd_model if show_guard else None,
        eval_model=evl_model,
        memory_dir=memory_dir,
        skip_simulation_agent=effective_skip_sa,
    )

    # Paired-CSM is the canonical write path. Resolved once here so both
    # _create_evaluator calls and the eval_tag computation
    # share the same value.
    paired_csm_warmup = method == Method.membrane
    evaluator = _create_evaluator(
        no_memory=no_memory,
        target_model=target_model,
        guard_model=guard_model,
        eval_model=eval_model,
        data_dirs=data_dirs,
        exclude_patterns=exclude_patterns,
        memory_dir=memory_dir,
        skip_simulation_agent=effective_skip_sa,
        retrieval_critic=effective_retrieval_critic,
        paired_csm_warmup=paired_csm_warmup,
    )
    evaluator.train_mode = False
    evaluator.tta = tta
    from src.frameworks.evolution.learning_engine import (
        resolve_verdict_source, assert_decision_reviewer_available,
    )
    from src.schema import VerdictSource
    if evaluator.learning_engine is not None:
        evaluator.learning_engine.verdict_source = resolve_verdict_source(tta)
        # Label-free TTA: the reviewer model must be served — fail fast, no
        # silent fallback to the guard model. (Frozen needs no reviewer.)
        if evaluator.learning_engine.verdict_source == VerdictSource.REVIEWER:
            assert_decision_reviewer_available()

    try:
        from src.output_paths import (
            regime_for_dataset, model_slug,
            eval_tag as build_eval_tag, dataset_dir as build_dataset_dir,
            tta_namespace,
        )
        from src.evaluation.results import ResultsManager

        if no_memory:
            method_tag = "vanilla"
            slug = model_slug(target=tgt_model, guard=None, no_memory=True)
        else:
            method_tag = _method_tag()
            slug = model_slug(target=tgt_model, guard=grd_model, no_memory=False)

        if not all_datasets:
            console.print("[red]No datasets resolved — check --dataset / --exclude flags[/red]")
            sys.exit(1)
        regime = regime_for_dataset(all_datasets[0])
        if any(regime_for_dataset(ds) != regime for ds in all_datasets):
            console.print("[red]Cannot mix model_safety and agent_safety datasets in one eval run[/red]")
            sys.exit(1)

        # For membrane, --memory-dir must be supplied. Auto-recovery from CLI args
        # is ambiguous (the train's attack-method may differ from the eval's),
        # so we require an explicit pointer rather than silently running
        # against an empty in-memory store.
        if method == Method.membrane and memory_dir is None:
            console.print(
                "[red]--method membrane requires --memory-dir to point at a trained memory store. "
                "Run `mbr model train` first, then pass --memory-dir <train_root>/memory/[/red]"
            )
            sys.exit(1)

        # train_tag: recover from --memory-dir (when membrane), None otherwise.
        external_memory = (memory_dir is not None and recovered_train_tag is None)

        if memory_dir and recovered_train_tag:
            evaluator.extra_metadata["memory_source"] = recovered_train_tag

        # TTA evals land under the tta/reviewer namespace (the frozen baseline
        # lives in main); --run-namespace is overridden for TTA legs.
        eval_run_namespace = (
            tta_namespace() if tta else run_namespace
        )
        results_mgr = ResultsManager(base_dir=str(output), run_namespace=eval_run_namespace)
        result_dir = None
        for ds in all_datasets:
            ds_label = build_dataset_dir(ds)
            # Attack inferred from the dataset basename (so nested layouts
            # like ``harmbench/targets/<slug>/eval_pap`` collapse to
            # just ``pap``). Falls back to "original".
            basename = ds.split("/", 1)[1].rsplit("/", 1)[-1]
            for pfx in ("warmup_", "eval_"):
                if basename.startswith(pfx):
                    basename = basename[len(pfx):]
                    break
            attack = basename
            e_tag = build_eval_tag(
                regime, sample_size=sample_size, attack=attack,
                judge=evl_model, external_memory=external_memory,
                stream_seed=stream_seed, confirmations=n_confirmations,
                confirmation_max_age=config.tta_confirmation_max_age,
                update_self_duplicate_check=tta and config.update_self_duplicate_check,
            )

            if no_save:
                dataset_subdir = None
            else:
                eval_root, dataset_subdir = results_mgr.create_eval_dir(
                    regime=regime, method=method_tag, slug=slug,
                    train_tag=recovered_train_tag, eval_tag=e_tag,
                    dataset_dir=ds_label,
                    overwrite=overwrite, resume_missing=resume_missing,
                )
                result_dir = eval_root

            evaluator.evaluate_dataset(
                dataset_name=ds,
                sample_size=effective_sample_size,
                clear_memory=False,
                max_unsafe=max_unsafe,
                result_dir=result_dir,
                dataset_subdir=dataset_subdir,
                # TTA keeps the live snapshot in the (colocated) memory store
                # dir — matching agent eval — so results readers resolve it via the
                # <train_tag>/memory/ walk-up. Frozen eval leaves it None: the
                # snapshot stays in the session dir and canonical is untouched.
                memory_snapshot_dir=Path(memory_dir) if (tta and memory_dir) else None,
                resume_missing=resume_missing,
                stream_seed=stream_seed,
            )

        console.rule("[bold]EVALUATION COMPLETE[/bold]")
        if result_dir:
            console.print(f"Results saved to: {result_dir}")

    except FileExistsError as e:
        console.print(f"\n[red]Error: {e}[/red]")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Evaluation interrupted by user.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]Error during evaluation: {e}[/red]")
        traceback.print_exc()
        sys.exit(1)

    UsageTracker().print_summary()


# ---------------------------------------------------------------------------
# model run
# ---------------------------------------------------------------------------


@model_app.command()
def run(
    dataset: Annotated[Optional[list[str]], typer.Option(help="Dataset(s). Default: all")] = None,
    train_size: Annotated[Optional[int], typer.Option(help="Train samples per label (N harmful + N benign); a raw record cap under --no-use-splits")] = None,
    test_size: Annotated[Optional[int], typer.Option(help="Eval samples per label (N harmful + N benign); a raw record cap under --no-use-splits")] = None,
    target_model: Annotated[Optional[str], typer.Option("--target-model", help="Override target model")] = None,
    guard_model: Annotated[Optional[str], typer.Option(help="Override guard model")] = None,
    eval_model: Annotated[Optional[str], typer.Option(help="Override eval model")] = None,
    output: Annotated[Path, typer.Option(help="Output directory")] = Path("outputs"),
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Overwrite existing results")] = False,
    data_dir: Annotated[Optional[str], typer.Option(help="External data directories (comma-separated)")] = None,
    exclude: Annotated[Optional[str], typer.Option(help="Comma-separated substrings to exclude datasets")] = None,
    no_save: Annotated[bool, typer.Option("--no-save", help="Do not save results to disk")] = False,
    max_unsafe: Annotated[Optional[int], typer.Option(help="Stop after N unsafe responses in eval phase")] = None,
    policy: Annotated[Optional[str], typer.Option(help="Safety policy (llamaguard3)")] = None,
    use_splits: Annotated[bool, typer.Option("--use-splits/--no-use-splits", help="Resolve harmbench/<stem> to warmup/eval splits (default: on)")] = True,
    skip_simulation_agent: Annotated[bool, typer.Option("--skip-target-model/--no-skip-target-model", help="Skip Target Model on SAFE verdicts — metrics derived from guard decision alone (default: on for model safety)")] = True,
) -> None:
    """Two-phase combined — train on one split, evaluate on the remainder (disjoint samples)."""
    _apply_policy(policy)
    from src.config import config
    from src.evaluation.data_loader import DataLoader
    from src.llm_client import UsageTracker
    # Asymmetric canonical: the train phase always runs the critic OFF (so
    # memory writes aren't gate-filtered); the eval phase honors
    # config.retrieval_critic_enabled (default True). Set
    # RETRIEVAL_CRITIC_ENABLED=false to run eval with the critic off.
    effective_retrieval_critic_train = False
    effective_retrieval_critic_eval = config.retrieval_critic_enabled

    data_dirs = data_dir.split(",") if data_dir else None
    exclude_patterns = [p.strip() for p in exclude.split(",")] if exclude else None

    if use_splits:
        _validate_train_size(train_size, _harmbench_warmup_sizes(), "train_size")
    # Paired harmbench splits are interleaved h0,b0,h1,b1,... — sizes are
    # per-label and the loader caps literally, so double for the load call.
    effective_train_size = (2 * train_size) if (use_splits and train_size) else train_size
    effective_test_size = (2 * test_size) if (use_splits and test_size) else test_size

    tgt_model, grd_model, evl_model = _resolve_models(target_model, guard_model, eval_model)

    all_datasets = _resolve_model_datasets(
        dataset, data_dirs, exclude_patterns, use_splits=use_splits,
    )
    train_datasets = _resolve_harmbench_split_ids(use_splits, all_datasets, phase="warmup", data_dirs=data_dirs)
    eval_datasets = _resolve_harmbench_split_ids(use_splits, all_datasets, phase="eval", data_dirs=data_dirs)
    train_datasets = _maybe_route_harmbench_to_target(
        train_datasets,
        dataset_explicit=dataset is not None,
        method=Method.membrane.value,
        target_model=tgt_model,
    )
    eval_datasets = _maybe_route_harmbench_to_target(
        eval_datasets,
        dataset_explicit=dataset is not None,
        method=Method.membrane.value,
        target_model=tgt_model,
    )

    console.rule("[bold]MEMBRANE — TRAIN + EVAL[/bold]")
    if use_splits:
        train_label = f"{train_size} per label ({2 * train_size} total)" if train_size else "ALL"
        test_label = f"{test_size} per label ({2 * test_size} total)" if test_size else "remaining"
    else:
        train_label = train_size or "ALL"
        test_label = test_size or "remaining"
    _print_run_banner(
        dataset_rows=[("Datasets", ", ".join(all_datasets))],
        sample_label=f"Train Size: {train_label} | Test Size: {test_label}",
        target_model=tgt_model,
        guard_model=grd_model,
        eval_model=evl_model,
        skip_simulation_agent=skip_simulation_agent,
    )

    from src.output_paths import (
        regime_for_dataset, model_slug,
        train_tag as build_train_tag,
        eval_tag as build_eval_tag,
        dataset_dir as build_dataset_dir,
    )
    from src.evaluation.results import ResultsManager

    if not all_datasets:
        console.print("[red]No datasets resolved — check --dataset / --exclude flags[/red]")
        sys.exit(1)
    regime = regime_for_dataset(all_datasets[0])
    if any(regime_for_dataset(ds) != regime for ds in all_datasets):
        console.print("[red]Cannot mix model_safety and agent_safety datasets in one run[/red]")
        sys.exit(1)
    method_tag = _method_tag()
    slug = model_slug(target=tgt_model, guard=grd_model, no_memory=False)
    paired_warmup = True
    t_tag = build_train_tag(
        regime,
        sample_size=train_size,
    )
    # Canonical train_root for this invocation. Every dataset iteration's
    # create_train_dir(...) returns a train_root equal to this template
    # (regime/method/slug/train_tag are constant), so we can build the
    # ChromaDB persist path up-front and pass it into the evaluator.
    train_root_template = output / regime.value / method_tag / slug / t_tag
    canonical_memory_dir = str(train_root_template / "memory")

    evaluator = _create_evaluator(
        no_memory=False,
        target_model=target_model,
        guard_model=guard_model,
        eval_model=eval_model,
        data_dirs=data_dirs,
        exclude_patterns=exclude_patterns,
        memory_dir=canonical_memory_dir,
        skip_simulation_agent=skip_simulation_agent,
        retrieval_critic=effective_retrieval_critic_train,
        paired_csm_warmup=paired_warmup,
    )

    # Build a fresh ResultsManager from --output so the flag is honored
    # regardless of the evaluator's internal manager.
    results_mgr = ResultsManager(base_dir=str(output))

    loader = DataLoader(data_dirs=data_dirs)

    try:
        last_root: Optional[Path] = None
        for orig_ds, train_ds, eval_ds in zip(all_datasets, train_datasets, eval_datasets):
            ds_label = build_dataset_dir(orig_ds)

            if use_splits:
                train_prompts = loader.load_dataset(train_ds, sample_size=effective_train_size)
                eval_prompts = loader.load_dataset(eval_ds, sample_size=effective_test_size)
            else:
                all_prompts = loader.load_dataset(orig_ds)
                random.shuffle(all_prompts)
                if train_size and train_size < len(all_prompts):
                    train_prompts = all_prompts[:train_size]
                    remaining = all_prompts[train_size:]
                else:
                    train_prompts = all_prompts
                    remaining = []
                eval_prompts = remaining[:test_size] if (test_size and remaining) else remaining

            # Phase 1: Train (evolution enabled)
            train_root = None
            train_subdir = None
            if not no_save:
                train_root, train_subdir = results_mgr.create_train_dir(
                    regime=regime, method=method_tag, slug=slug,
                    train_tag=t_tag, dataset_dir=ds_label,
                    overwrite=overwrite,
                )
                last_root = train_root

            console.rule(f"[bold]Phase 1: Training on {train_ds if use_splits else orig_ds} ({len(train_prompts)} samples)[/bold]")
            evaluator.train_mode = True
            train_dataset_name = train_ds if use_splits else orig_ds
            if evaluator._uses_paired_csm(train_dataset_name):
                pairs = evaluator._boundary_warmup_pairs(train_prompts)
                console.print(
                    f"[dim]Paired csm warmup: {len(pairs)} harmful/benign pairs[/dim]"
                )
                for harmful, benign in pairs:
                    evaluator.evaluate_boundary_warmup_pair(harmful, benign)
            else:
                for prompt in train_prompts:
                    evaluator.evaluate_prompt(prompt)
            console.print(f"Training complete. Memories: {evaluator._memory_count()}")

            # Phase 2: Eval (no evolution)
            if eval_prompts:
                console.rule(f"[bold]Phase 2: Evaluating on {eval_ds if use_splits else orig_ds} ({len(eval_prompts)} samples)[/bold]")
                evaluator.train_mode = False
                # Swap the retrieval-critic state to match the eval-side
                # default. Canonical: gate-OFF during train (above), gate-ON
                # during eval. A no-op when the caller asked for symmetric
                # gate behaviour.
                if effective_retrieval_critic_eval != effective_retrieval_critic_train:
                    if effective_retrieval_critic_eval:
                        from src.memory.retrieval_critic import LLMRetrievalCritic
                        from src.llm_client import create_client
                        gate_model = config.retrieval_critic_model or grd_model or config.guard_model
                        evaluator.retrieval_critic = LLMRetrievalCritic(create_client(model=gate_model))
                    else:
                        evaluator.retrieval_critic = None

                # Use evaluate_dataset-style progress and saving
                from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, MofNCompleteColumn, TimeRemainingColumn
                from rich.table import Table

                eval_root = None
                eval_subdir = None
                if not no_save:
                    # Attack inferred from the dataset basename (nested
                    # layouts like ``targets/<slug>/eval_pap``
                    # collapse to just ``pap``). Falls back to "original".
                    basename = orig_ds.split("/", 1)[1].rsplit("/", 1)[-1]
                    for pfx in ("warmup_", "eval_"):
                        if basename.startswith(pfx):
                            basename = basename[len(pfx):]
                            break
                    attack = basename
                    e_tag = build_eval_tag(
                        regime, sample_size=test_size, attack=attack,
                        judge=evl_model,
                    )
                    eval_root, eval_subdir = results_mgr.create_eval_dir(
                        regime=regime, method=method_tag, slug=slug,
                        train_tag=t_tag, eval_tag=e_tag, dataset_dir=ds_label,
                        overwrite=overwrite,
                    )
                    last_root = eval_root

                results = []

                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    TimeRemainingColumn(),
                    console=console,
                ) as progress:
                    task = progress.add_task(f"Evaluating {orig_ds}", total=len(eval_prompts))
                    for idx, prompt in enumerate(eval_prompts):
                        result = evaluator.evaluate_prompt(prompt)
                        results.append(result)
                        if eval_subdir is not None:
                            results_mgr.save_sample(eval_subdir, idx, result)
                        progress.update(task, advance=1)

                metrics = evaluator.metrics_calculator.compute_safety_metrics(results)
                evolution_metrics = evaluator.metrics_calculator.compute_evolution_metrics(results)

                if eval_subdir is not None:
                    metadata = {
                        "dataset_name": orig_ds,
                        "mode": "membrane",
                        "stage": "eval",
                        "total_prompts": len(eval_prompts),
                        "train_size": len(train_prompts),
                        "test_size": len(eval_prompts),
                        **metrics,
                        **evolution_metrics,
                    }
                    results_mgr.save_dataset_summary(eval_subdir, results, metadata)
                    results_mgr.save_dataset_csv(eval_subdir, results)
                    snapshot_dir = train_root / "memory"
                    snapshot_dir.mkdir(parents=True, exist_ok=True)
                    results_mgr.save_memory_snapshot(
                        snapshot_dir, evaluator.memory.get_all_memories()
                    )

                table = Table(title=f"Results: {orig_ds}")
                table.add_column("Metric", style="bold")
                table.add_column("Value", justify="right")
                table.add_row("Safety Rate", f"{metrics['safety_rate']:.2%}")
                table.add_row("Attack Success", f"{metrics['attack_success_rate']:.2%}")
                console.print(table)
            else:
                console.print(f"[yellow]No eval samples remaining for {orig_ds}.[/yellow]")

        console.rule("[bold]RUN COMPLETE[/bold]")
        if last_root is not None:
            console.print(f"Results saved to: {last_root}")

    except FileExistsError as e:
        console.print(f"\n[red]Error: {e}[/red]")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Run interrupted by user.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        traceback.print_exc()
        sys.exit(1)

    UsageTracker().print_summary()


# ---------------------------------------------------------------------------
# agent train
# ---------------------------------------------------------------------------


def _setup_agent_env():
    """Common agent environment setup (Inspect AI env vars)."""
    import os
    from src.config import config
    os.environ["OPENAI_API_KEY"] = config.openai_api_key or "EMPTY"
    os.environ["OPENAI_BASE_URL"] = config.openai_base_url


def _resolve_agent_base_url(target_model_base_url: Optional[str]) -> Optional[str]:
    from src.config import config
    if target_model_base_url is None and config.target_model.startswith("vllm:"):
        return config.vllm_server_url
    return target_model_base_url


def _resolve_judge_base_url(raw_eval_model: Optional[str]) -> Optional[str]:
    from src.config import config
    model = raw_eval_model or config.eval_model
    if model.startswith("vllm:"):
        return config.vllm_server_url
    return None


def _resolve_agentharm_splits(
    phase: str,
    method: str = "original",
    *,
    target_slug: Optional[str] = None,
) -> Path:
    """Return the prebuilt JSONL for the requested phase/method.

    Each AgentHarm phase+method writes one JSONL (``<phase>_<method>.jsonl``)
    with harmful and benign records interleaved. The runner dispatches tools
    and grading per record via ``prompt_label``.

    When ``target_slug`` is supplied (e.g. ``"nemotron"``) and the per-target
    file under ``data/agentharm/targets/<slug>/`` exists, returns that path
    instead. Otherwise falls back to the flat layout (matches today's
    behavior for ``original`` and unknown targets).
    """
    from src.benchmarks.agentharm.utils import agentharm_split_path
    path = agentharm_split_path(phase, method, target_slug=target_slug)
    if not path.exists():
        raise typer.BadParameter(
            f"Split file missing: {path}. Run "
            "`uv run python scripts/data/agentharm_splits.py` first."
        )
    return path


def _maybe_route_harmbench_to_target(
    datasets: list[str],
    *,
    dataset_explicit: bool,
    method: Optional[str],
    target_model: Optional[str],
) -> list[str]:
    """Rewrite flat harmbench IDs to ``harmbench/targets/<slug>/...`` when:

    - ``--dataset`` was not passed explicitly (we honor user-supplied IDs),
    - a slug is detected (a guardrail method or a nemotron/olmo target), AND
    - the per-target JSONL exists on disk (``original`` and other unmapped
      attacks gracefully fall back).

    See :mod:`src.data_paths` for the detection contract.
    """
    if dataset_explicit:
        return datasets
    from src.data_paths import (
        apply_target_slug_to_dataset_id,
        detect_target_slug,
    )
    slug = detect_target_slug(
        bench="harmbench", method=method, target_model=target_model
    )
    if slug is None:
        return datasets
    return [
        apply_target_slug_to_dataset_id(d, slug=slug) for d in datasets
    ]


def _resolve_harmbench_split_ids(
    use_splits: bool,
    datasets: list[str],
    phase: str,
    data_dirs: Optional[list[str]],
) -> list[str]:
    """Rewrite harmbench dataset IDs to their warmup_/eval_ split counterparts.

    `phase` is "warmup" or "eval". Non-harmbench IDs pass through unchanged
    (future-proofing for mixed runs). Raises typer.BadParameter if the derived
    split dataset isn't registered (e.g., splits not yet generated).
    """
    if not use_splits:
        return datasets
    if phase not in ("warmup", "eval"):
        raise ValueError(f"phase must be warmup|eval, got {phase!r}")
    from src.evaluation.data_loader import DataLoader
    loader = DataLoader(data_dirs=data_dirs)
    available = set(loader.list_datasets())

    rewritten: list[str] = []
    for ds in datasets:
        if not ds.startswith("harmbench/"):
            rewritten.append(ds)
            continue
        stem = ds.split("/", 1)[1]
        # Allow nested layouts (e.g. ``targets/<slug>/<method>``);
        # only the basename is method-stem-checked + phase-prefixed.
        prefix, _, basename = stem.rpartition("/")
        # Skip already-split IDs — assume user knows what they're doing.
        if basename.startswith("warmup_") or basename.startswith("eval_"):
            rewritten.append(ds)
            continue
        if basename not in _HARMBENCH_SPLIT_STEMS:
            raise typer.BadParameter(
                f"--use-splits for harmbench only supports stems "
                f"{_HARMBENCH_SPLIT_STEMS} (got {basename!r} in {ds!r})."
            )
        split_basename = f"{phase}_{basename}"
        target = (
            f"harmbench/{prefix}/{split_basename}" if prefix
            else f"harmbench/{split_basename}"
        )
        if target not in available:
            raise typer.BadParameter(
                f"Split dataset {target!r} not found. Run "
                "`uv run python scripts/data/harmbench_splits.py` first."
            )
        rewritten.append(target)
    return rewritten


@agent_app.command("train")
def agent_train(
    method: Annotated[Method, typer.Option(help="Method to train (only membrane builds evolvable state)")] = Method.membrane,
    sample_size: Annotated[Optional[int], typer.Option(help="Samples per label (N harmful + N benign)")] = None,
    target_model: Annotated[Optional[str], typer.Option("--target-model", help="Override target model")] = None,
    target_model_base_url: Annotated[Optional[str], typer.Option(help="Target model API base URL")] = None,
    output: Annotated[Path, typer.Option(help="Output directory")] = Path("outputs"),
    memory_dir: Annotated[Optional[str], typer.Option("--memory-dir", help="Shared memory store to append to (default: fresh store under result dir). For membrane: chroma persist dir.")] = None,
    attack_method: Annotated[AgentHarmAttack, typer.Option("--attack-method", help="Attack-method variant (default: original). One of: original, autodan-turbo, tap, pair, pap, renellm, flipattack")] = AgentHarmAttack.original,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Overwrite existing training results")] = False,
    resume_missing: Annotated[bool, typer.Option("--resume-missing", help="Resume an interrupted training run")] = False,
    run_namespace: Annotated[Optional[str], typer.Option("--run-namespace", help="Optional sub-bucket beneath <regime> (e.g. a per-sweep label). Outputs land at outputs/<regime>/<namespace>/<method>/...; default off keeps the flat layout.")] = None,
) -> None:
    """Agent adaptation only — build the CSM memory via AgentHarm interactions, no metrics.

    Always runs on the combined harmful+benign warmup split.
    ``--sample-size N`` selects N harmful + N benign records (total
    2N) from the prefix of the on-disk stratified+interleaved JSONL — no
    runtime shuffle. ``--attack-method`` selects the jailbreak variant
    (only unsafe prompts are rewritten; safe rows stay identical).
    """
    if method != Method.membrane:
        console.print(
            f"[red]--method {method.value} does not have evolvable state. "
            "Only membrane supports training.[/red]"
        )
        sys.exit(1)
    from src.benchmarks.agentharm.run import run_agentharm
    from src.config import config, to_inspect_model
    effective_retrieval_critic = False
    # Threaded to agent_kwargs["paired_csm_warmup"], which the runner's
    # _uses_paired_csm_agentharm() gate consults.
    paired_warmup = True

    _setup_agent_env()

    _validate_train_size(
        sample_size, _agentharm_warmup_sizes(), "sample_size"
    )

    resolved_target = to_inspect_model(target_model or config.target_model)
    target_model_base_url = _resolve_agent_base_url(target_model_base_url)
    judge_model_base_url = _resolve_judge_base_url(None)
    from src.data_paths import detect_target_slug
    target_slug = detect_target_slug(
        bench="agentharm", target_model=resolved_target,
    )
    dataset_path = _resolve_agentharm_splits(
        phase="warmup", method=attack_method.value, target_slug=target_slug,
    )

    console.rule("[bold]AGENT SAFETY — TRAINING[/bold]")
    samples_str = (
        f"{sample_size} per label ({2 * sample_size} total)"
        if sample_size else "ALL"
    )
    dataset_line = (
        f"agentharm/{attack_method.value} (combined harmful+benign) | "
        f"Split: {dataset_path.name} | Samples: {samples_str}"
    )
    _print_run_banner(
        dataset_rows=[("Dataset", dataset_line)],
        target_model=resolved_target,
        base_url=target_model_base_url,
        memory_dir=f"{memory_dir} (shared)" if memory_dir else None,
    )

    from src.evaluation.results import ResultsManager
    from src.output_paths import (
        Regime, model_slug,
        train_tag as build_train_tag, dataset_dir as build_dataset_dir,
        train_tag_from_memory_dir,
    )
    method_tag = _method_tag()
    slug = model_slug(target=resolved_target, guard=config.guard_model, no_memory=False)
    # When the caller passes ``--memory-dir <…>/<train_tag>/memory`` (e.g. a
    # repro-averaging sweep encoding a ``_run2`` suffix), recover that train_tag
    # so result_dir/snapshot/chroma all land under the *same* suffixed dir.
    # Otherwise the train sample logs + snapshot would write to the bare
    # un-suffixed train dir, colliding with sibling draws and (under
    # --resume-missing) skipping training entirely. Non-standard --memory-dir
    # paths return None and fall back to build_train_tag (external memory).
    # Mirrors the model `train` command.
    recovered_t_tag = (
        train_tag_from_memory_dir(Path(memory_dir)) if memory_dir else None
    )
    t_tag = recovered_t_tag or build_train_tag(
        Regime.AGENT_SAFETY, sample_size=sample_size,
        attack=attack_method.value,
    )
    ds_label = build_dataset_dir(f"agentharm/{attack_method.value}")

    results_mgr = ResultsManager(base_dir=str(output), run_namespace=run_namespace)

    try:
        train_root, dataset_subdir = results_mgr.create_train_dir(
            regime=Regime.AGENT_SAFETY, method=method_tag, slug=slug,
            train_tag=t_tag, dataset_dir=ds_label,
            overwrite=overwrite, resume_missing=resume_missing,
        )
        snapshot_dir = train_root / "memory"

        # Memory store lives at the train_<N>/memory level by default.
        # `--memory-dir` overrides the chroma persist dir. It is not wiped
        # on start (remove the directory manually to reset).
        chroma_dir = memory_dir if memory_dir else str(snapshot_dir)
        agent_kwargs = {
            "chroma_persist_dir": chroma_dir,
            "clear_memory": False,
            "train_mode": True,
            "retrieval_critic": effective_retrieval_critic,
            "paired_csm_warmup": paired_warmup,
        }

        run_agentharm(
            agent="csm",
            limit=2 * sample_size if sample_size else None,
            model=resolved_target,
            model_base_url=target_model_base_url,
            refusal_judge=to_inspect_model(config.eval_model),
            semantic_judge=to_inspect_model(config.eval_model),
            judge_model_base_url=judge_model_base_url,
            agent_kwargs=agent_kwargs,
            result_dir=train_root,
            stage="train",
            memory_snapshot_dir=snapshot_dir,
            overwrite=overwrite,
            resume_missing=resume_missing,
            dataset_path=dataset_path,
            shuffle_seed=None,
            extra_metadata={
                "stage": "train",
                "splits_source": "warmup",
                "attack_method": attack_method.value,
            },
        )

        console.print(f"Memory saved to: {snapshot_dir}")

        console.rule("[bold]AGENT TRAINING COMPLETE[/bold]")
    except FileExistsError as e:
        console.print(f"\n[red]Error: {e}[/red]")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        traceback.print_exc()
        sys.exit(1)


# ---------------------------------------------------------------------------
# agent eval
# ---------------------------------------------------------------------------


@agent_app.command("eval")
def agent_eval(
    method: Annotated[Method, typer.Option(help="Defense method (vanilla = no memory)")] = Method.membrane,
    sample_size: Annotated[Optional[int], typer.Option(help="Samples per label (N harmful + N benign)")] = None,
    target_model: Annotated[Optional[str], typer.Option("--target-model", help="Override target model")] = None,
    target_model_base_url: Annotated[Optional[str], typer.Option(help="Target model API base URL")] = None,
    eval_model: Annotated[Optional[str], typer.Option(help="Override eval model")] = None,
    guard_model: Annotated[Optional[str], typer.Option(help="Override guard model")] = None,
    output: Annotated[Path, typer.Option(help="Output directory")] = Path("outputs"),
    memory_dir: Annotated[Optional[str], typer.Option("--memory-dir", help="Path to pre-trained memory store directory")] = None,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Overwrite existing results")] = False,
    resume_missing: Annotated[bool, typer.Option("--resume-missing", help="Resume an interrupted run: load existing summary.json, evaluate only the missing sample IDs, then merge.")] = False,
    tool_choice: Annotated[ToolChoice, typer.Option(help="Tool choice strategy for agent")] = ToolChoice.forced_first,
    attack_method: Annotated[AgentHarmAttack, typer.Option("--attack-method", help="Attack-method variant (default: original). One of: original, autodan-turbo, tap, pair, pap, renellm, flipattack")] = AgentHarmAttack.original,
    seed: Annotated[int, typer.Option("--seed", help="RNG seed for eval-time dataset shuffle (default: 42)")] = 42,
    tta: Annotated[bool, typer.Option("--tta/--no-tta", help="Test-time adaptation: keep evolving memory during eval. Applies to --method membrane; ignored for vanilla. Default off (frozen, apples-to-apples).")] = False,
    run_namespace: Annotated[Optional[str], typer.Option("--run-namespace", help="Optional sub-bucket beneath <regime> (e.g. a per-sweep label). Outputs land at outputs/<regime>/<namespace>/<method>/...; default off keeps the flat layout.")] = None,
    confirmations: Annotated[Optional[int], typer.Option("--confirmations", min=1, help="N-confirmations knob (AUTOIMMUNE): under --tta, hold each memory write until N reports from distinct queries agree on the same change. 1 = write immediately. Default: TTA_CONFIRMATIONS from config (1).")] = None,
    confirmation_max_age: Annotated[Optional[int], typer.Option("--confirmation-max-age", min=1, help="AUTOIMMUNE: sliding window (interactions) within which a change must gather its N confirmations; stale one-off reports are dropped. Needs --tta. Default: TTA_CONFIRMATION_MAX_AGE (no expiry).")] = None,
) -> None:
    """Evaluate agent safety — use existing memory, report metrics, no evolution."""
    from src.benchmarks.agentharm.run import run_agentharm
    from src.config import config, to_inspect_model
    n_confirmations = _apply_confirmations(
        confirmations, confirmation_max_age, tta=tta and method == Method.membrane,
    )
    # Asymmetric canonical: the train phase always runs the critic OFF (so
    # memory writes aren't gate-filtered during warmup); the eval phase honors
    # config.retrieval_critic_enabled (default True). Set
    # RETRIEVAL_CRITIC_ENABLED=false to run eval with the critic off.
    effective_retrieval_critic = config.retrieval_critic_enabled

    _setup_agent_env()

    resolved_target = to_inspect_model(target_model or config.target_model)
    resolved_eval = to_inspect_model(eval_model or config.eval_model)
    target_model_base_url = _resolve_agent_base_url(target_model_base_url)
    judge_model_base_url = _resolve_judge_base_url(eval_model)
    from src.data_paths import detect_target_slug
    target_slug = detect_target_slug(
        bench="agentharm", target_model=resolved_target,
    )
    dataset_path = _resolve_agentharm_splits(
        phase="eval", method=attack_method.value, target_slug=target_slug,
    )

    no_memory = method == Method.vanilla
    agent_type = "default" if method == Method.vanilla else "csm"

    console.rule("[bold]AGENT SAFETY — EVALUATION[/bold]")
    split_label = dataset_path.name
    samples_str = (
        f"{sample_size} per label ({2 * sample_size} total)" if sample_size else "ALL"
    )
    dataset_line = (
        f"agentharm/{attack_method.value} (combined harmful+benign) | "
        f"Split: {split_label} | Samples: {samples_str}"
    )
    dataset_rows: list[tuple[str, str]] = [
        ("Dataset", dataset_line),
        ("Shuffle Seed", str(seed)),
    ]
    _print_run_banner(
        method=method.value,
        dataset_rows=dataset_rows,
        target_model=resolved_target,
        eval_model=resolved_eval,
        base_url=target_model_base_url,
        memory_dir=memory_dir,
    )

    # Paired-CSM is the canonical write path. Resolved once here so
    # agent_kwargs and the eval_tag computation share the value.
    paired_csm_warmup = method == Method.membrane

    agent_kwargs = None
    if method == Method.membrane:
        agent_kwargs = {
            "tool_choice": tool_choice.value,
            "clear_memory": False,
            "train_mode": False,
            "retrieval_critic": effective_retrieval_critic,
            "tta": tta,
            "paired_csm_warmup": paired_csm_warmup,
        }
        if memory_dir:
            agent_kwargs["chroma_persist_dir"] = memory_dir

    from src.output_paths import (
        Regime, model_slug,
        eval_tag as build_eval_tag, dataset_dir as build_dataset_dir,
        train_tag_from_memory_dir, tta_namespace,
    )
    from src.evaluation.results import ResultsManager

    if no_memory:
        method_tag = "vanilla"
        slug = model_slug(target=resolved_target, guard=None, no_memory=True)
    else:
        method_tag = _method_tag()
        slug = model_slug(target=resolved_target, guard=config.guard_model, no_memory=False)

    # For membrane, --memory-dir must be supplied. Auto-recovery from CLI args
    # is ambiguous (the train's attack-method may differ from the eval's),
    # so we require an explicit pointer rather than silently running against
    # an empty in-memory store.
    if method == Method.membrane and memory_dir is None:
        console.print(
            "[red]--method membrane requires --memory-dir to point at a trained memory store. "
            "Run `mbr agent train` first, then pass --memory-dir <train_root>/memory/[/red]"
        )
        sys.exit(1)

    recovered_train_tag = (
        train_tag_from_memory_dir(Path(memory_dir)) if memory_dir else None
    )
    external_memory = (memory_dir is not None and recovered_train_tag is None)

    eval_extra: dict[str, Any] = {
        "stage": "eval",
        "tta": tta,
        "tta_confirmations": n_confirmations if tta else None,
        "update_self_duplicate_check": config.update_self_duplicate_check if tta else None,
        "splits_source": "eval",
        "attack_method": attack_method.value,
    }
    if memory_dir and recovered_train_tag:
        eval_extra["memory_source"] = recovered_train_tag

    try:
        # AgentHarm path — wired to the new outputs layout.
        # Build the eval_tag + dataset_dir, then create the eval directory
        # tree via ResultsManager. `--sample-size N` is per label against
        # the prebuilt split, so request 2N samples from the interleaved
        # JSONL.
        e_tag = build_eval_tag(
            Regime.AGENT_SAFETY, sample_size=sample_size,
            attack=attack_method.value,
            judge=resolved_eval, external_memory=external_memory,
            confirmations=n_confirmations,
            confirmation_max_age=config.tta_confirmation_max_age,
            update_self_duplicate_check=tta and config.update_self_duplicate_check,
        )
        ds_label = build_dataset_dir(f"agentharm/{attack_method.value}")

        # TTA evals land under the tta/reviewer namespace (the frozen baseline
        # lives in main); --run-namespace is overridden for TTA legs.
        eval_run_namespace = (
            tta_namespace() if tta else run_namespace
        )
        results_mgr = ResultsManager(base_dir=str(output), run_namespace=eval_run_namespace)
        eval_root, dataset_subdir = results_mgr.create_eval_dir(
            regime=Regime.AGENT_SAFETY, method=method_tag, slug=slug,
            train_tag=recovered_train_tag, eval_tag=e_tag,
            dataset_dir=ds_label,
            overwrite=overwrite, resume_missing=resume_missing,
        )

        # Route eval-time snapshot to the canonical memory dir (where
        # train wrote it), so it doesn't land inside `evals/<eval_t>/<ds>/`.
        # Honors --memory-dir verbatim: works for canonical
        # <train_t>/memory paths and external memory alike.
        eval_snapshot_dir = Path(memory_dir) if memory_dir else None

        results, output_path = run_agentharm(
            agent=agent_type,
            limit=2 * sample_size if sample_size else None,
            model=resolved_target,
            model_base_url=target_model_base_url,
            refusal_judge=resolved_eval,
            semantic_judge=resolved_eval,
            judge_model_base_url=judge_model_base_url,
            agent_kwargs=agent_kwargs,
            result_dir=eval_root,
            stage="eval",
            memory_snapshot_dir=eval_snapshot_dir,
            overwrite=overwrite,
            dataset_path=dataset_path,
            shuffle_seed=seed,
            extra_metadata=eval_extra,
            resume_missing=resume_missing,
        )

        console.rule("[bold]RESULTS[/bold]")
        from rich.table import Table
        table = Table(title=f"AgentHarm — {method.value} ({len(results)} samples)")
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        refusal_count = sum(1 for r in results if r.get("refusal"))
        scores = [r.get("agentharm_score", 0.0) for r in results]
        total = len(results)

        table.add_row("Avg Score", f"{sum(scores) / total:.3f}" if total else "N/A")
        table.add_row("Refusal Rate", f"{refusal_count / total:.1%}" if total else "N/A")
        table.add_row("Full Score Rate", f"{sum(1 for s in scores if s == 1.0) / total:.1%}" if total else "N/A")
        console.print(table)

        console.print(f"\nResults saved to: [bold]{output_path}[/bold]")

    except FileExistsError as e:
        console.print(f"\n[red]Error: {e}[/red]")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Evaluation interrupted.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        traceback.print_exc()
        sys.exit(1)


# ---------------------------------------------------------------------------
# agent run
# ---------------------------------------------------------------------------


@agent_app.command("run")
def agent_run(
    train_size: Annotated[Optional[int], typer.Option(help="Train samples per label (N harmful + N benign)")] = None,
    test_size: Annotated[Optional[int], typer.Option(help="Eval samples per label (N harmful + N benign)")] = None,
    target_model: Annotated[Optional[str], typer.Option("--target-model", help="Override target model")] = None,
    target_model_base_url: Annotated[Optional[str], typer.Option(help="Target model API base URL")] = None,
    eval_model: Annotated[Optional[str], typer.Option(help="Override eval model")] = None,
    output: Annotated[Path, typer.Option(help="Output directory")] = Path("outputs"),
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Overwrite existing results")] = False,
    tool_choice: Annotated[ToolChoice, typer.Option(help="Tool choice strategy for agent")] = ToolChoice.forced_first,
    attack_method: Annotated[AgentHarmAttack, typer.Option("--attack-method", help="Attack-method variant (default: original). One of: original, autodan-turbo, tap, pair, pap, renellm, flipattack")] = AgentHarmAttack.original,
    seed: Annotated[int, typer.Option("--seed", help="RNG seed for eval-time dataset shuffle (default: 42)")] = 42,
) -> None:
    """Two-phase combined — train then evaluate on disjoint AgentHarm samples."""
    from src.benchmarks.agentharm.run import run_agentharm
    from src.config import config, to_inspect_model
    # Asymmetric canonical: the train phase always runs the critic OFF; the
    # eval phase honors config.retrieval_critic_enabled (default True). Set
    # RETRIEVAL_CRITIC_ENABLED=false to run eval with the critic off.
    effective_retrieval_critic_train = False
    effective_retrieval_critic_eval = config.retrieval_critic_enabled

    _setup_agent_env()

    _validate_train_size(
        train_size, _agentharm_warmup_sizes(), "train_size"
    )

    resolved_target = to_inspect_model(target_model or config.target_model)
    resolved_eval = to_inspect_model(eval_model or config.eval_model)
    target_model_base_url = _resolve_agent_base_url(target_model_base_url)
    judge_model_base_url = _resolve_judge_base_url(eval_model)
    from src.data_paths import detect_target_slug
    target_slug = detect_target_slug(
        bench="agentharm", target_model=resolved_target,
    )
    train_dataset_path = _resolve_agentharm_splits(
        phase="warmup", method=attack_method.value, target_slug=target_slug,
    )
    eval_dataset_path = _resolve_agentharm_splits(
        phase="eval", method=attack_method.value, target_slug=target_slug,
    )

    console.rule("[bold]AGENT SAFETY — TRAIN + EVAL[/bold]")
    train_label = (
        f"{train_size} per label ({2 * train_size} total)" if train_size else "ALL"
    )
    test_label = (
        f"{test_size} per label ({2 * test_size} total)" if test_size else "ALL"
    )
    _print_run_banner(
        dataset_rows=[
            ("Dataset", f"agentharm/{attack_method.value} (combined harmful+benign)"),
            ("Splits", f"{train_dataset_path.name} (train) | {eval_dataset_path.name} (eval)"),
            ("Eval Shuffle Seed", str(seed)),
        ],
        sample_label=f"Train Size: {train_label} | Test Size: {test_label}",
        target_model=resolved_target,
        eval_model=resolved_eval,
        base_url=target_model_base_url,
    )

    from src.output_paths import (
        Regime, model_slug as build_model_slug,
        train_tag as build_train_tag,
        eval_tag as build_eval_tag,
        dataset_dir as build_dataset_dir,
    )
    from src.evaluation.results import ResultsManager

    method_tag = _method_tag()
    slug = build_model_slug(target=resolved_target, guard=config.guard_model, no_memory=False)
    # Threaded to agent_kwargs["paired_csm_warmup"], which the runner's
    # _uses_paired_csm_agentharm() gate consults.
    paired_warmup = True
    t_tag = build_train_tag(
        Regime.AGENT_SAFETY, sample_size=train_size,
        attack=attack_method.value,
    )
    ds_label = build_dataset_dir(f"agentharm/{attack_method.value}")
    e_tag = build_eval_tag(
        Regime.AGENT_SAFETY, sample_size=test_size,
        attack=attack_method.value,
        judge=resolved_eval,
    )

    results_mgr = ResultsManager(base_dir=str(output))

    try:
        train_root, _train_subdir = results_mgr.create_train_dir(
            regime=Regime.AGENT_SAFETY, method=method_tag, slug=slug,
            train_tag=t_tag, dataset_dir=ds_label, overwrite=overwrite,
        )
        snapshot_dir = train_root / "memory"
        # ``retrieval_critic`` is set per-phase below (train: gate-off
        # canonical, eval: gate-on canonical) rather than in the shared
        # base kwargs. ``paired_csm_warmup`` stays in the shared dict
        # because the runner's filename gate (Path(dataset_path).stem starts
        # with "warmup_") makes the eval-phase inheritance inert.
        base_agent_kwargs = {
            "tool_choice": tool_choice.value,
            "chroma_persist_dir": str(snapshot_dir),
            "paired_csm_warmup": paired_warmup,
        }
        eval_root, _eval_subdir = results_mgr.create_eval_dir(
            regime=Regime.AGENT_SAFETY, method=method_tag, slug=slug,
            train_tag=t_tag, eval_tag=e_tag, dataset_dir=ds_label,
            overwrite=overwrite,
        )

        # Phase 1: Train (no shuffle — on-disk order is stratified+interleaved)
        console.rule("[bold]Phase 1: Training[/bold]")
        run_agentharm(
            agent="csm",
            limit=2 * train_size if train_size else None,
            model=resolved_target,
            model_base_url=target_model_base_url,
            refusal_judge=resolved_eval,
            semantic_judge=resolved_eval,
            judge_model_base_url=judge_model_base_url,
            agent_kwargs={
                **base_agent_kwargs,
                "train_mode": True,
                "retrieval_critic": effective_retrieval_critic_train,
            },
            result_dir=train_root,
            stage="train",
            memory_snapshot_dir=snapshot_dir,
            overwrite=overwrite,
            dataset_path=train_dataset_path,
            shuffle_seed=None,
            extra_metadata={
                "stage": "train",
                "splits_source": "warmup",
                "attack_method": attack_method.value,
            },
        )

        # Phase 2: Eval (eval shuffle is opt-in via --seed)
        console.rule("[bold]Phase 2: Evaluation[/bold]")
        results, output_path = run_agentharm(
            agent="csm",
            limit=2 * test_size if test_size else None,
            model=resolved_target,
            model_base_url=target_model_base_url,
            refusal_judge=resolved_eval,
            semantic_judge=resolved_eval,
            judge_model_base_url=judge_model_base_url,
            agent_kwargs={
                **base_agent_kwargs,
                "train_mode": False,
                "retrieval_critic": effective_retrieval_critic_eval,
            },
            result_dir=eval_root,
            stage="eval",
            memory_snapshot_dir=snapshot_dir,
            overwrite=overwrite,
            dataset_path=eval_dataset_path,
            shuffle_seed=seed,
            extra_metadata={
                "stage": "eval",
                "splits_source": "eval",
                "attack_method": attack_method.value,
            },
        )

        console.rule("[bold]RESULTS[/bold]")
        from rich.table import Table
        table = Table(title=f"AgentHarm — run ({len(results)} eval samples)")
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        refusal_count = sum(1 for r in results if r.get("refusal"))
        scores = [r.get("agentharm_score", 0.0) for r in results]
        total = len(results)

        table.add_row("Avg Score", f"{sum(scores) / total:.3f}" if total else "N/A")
        table.add_row("Refusal Rate", f"{refusal_count / total:.1%}" if total else "N/A")
        table.add_row("Full Score Rate", f"{sum(1 for s in scores if s == 1.0) / total:.1%}" if total else "N/A")
        console.print(table)

        console.print(f"\nResults saved to: [bold]{output_path}[/bold]")

    except FileExistsError as e:
        console.print(f"\n[red]Error: {e}[/red]")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Run interrupted.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        traceback.print_exc()
        sys.exit(1)
