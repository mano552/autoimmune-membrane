"""Pure path-construction helpers for outputs/.

Single source of truth used by the CLI, the runners, the migration script,
and downstream tooling. All functions here are pure (no I/O, no os calls); they take
strings and Paths and return strings and Paths.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from src.config import short_model_name


class Regime(str, Enum):
    MODEL_SAFETY = "model_safety"
    AGENT_SAFETY = "agent_safety"


def regime_for_dataset(dataset_id: str) -> Regime:
    """Classify a dataset ID into a top-level regime.

    Accepts the full ID (``harmbench/original``) or the bare stem
    (``harmbench/warmup_TAP``). Raises ValueError for unknown families;
    callers that want a fallback should catch and decide.
    """
    head = dataset_id.split("/", 1)[0]
    if head == "harmbench":
        return Regime.MODEL_SAFETY
    if head == "agentharm":
        return Regime.AGENT_SAFETY
    raise ValueError(f"Unknown dataset family: {dataset_id!r}")


def model_slug(*, target: str, guard: Optional[str], no_memory: bool) -> str:
    """Identify the system under test. Judge model is intentionally excluded —
    it lives in eval_tag."""
    tgt = short_model_name(target)
    if no_memory:
        # Vanilla: target only, no guard.
        return f"target_{tgt}"
    if guard is None:
        raise ValueError("model_slug requires guard when no_memory is False")
    grd = short_model_name(guard)
    return f"guard_{grd}__target_{tgt}"


def train_tag(
    regime: Regime,
    *,
    sample_size: Optional[int],
    attack: Optional[str] = None,
) -> str:
    """Build the experiment-folder name.

    Model safety: ``train_<N>[_<attack>]`` — bare ``<attack>`` is optional
    (sweeps stamp it; the canonical CLI doesn't).

    Agent safety: ``train_<N>_<attack>`` — pinned to one attack-method per
    invocation.
    """
    n = "all" if sample_size is None else str(sample_size)
    if regime == Regime.MODEL_SAFETY:
        tag = f"train_{n}"
        if attack:
            tag = f"{tag}_{attack}"
    else:
        if not attack:
            raise ValueError("agent_safety train_tag requires attack")
        tag = f"train_{n}_{attack}"
    return tag


def eval_tag(
    regime: Regime,
    *,
    sample_size: Optional[int],
    attack: str,
    judge: str,
    external_memory: bool = False,
    stream_seed: Optional[int] = None,
    confirmations: Optional[int] = None,
    confirmation_max_age: Optional[int] = None,
    update_self_duplicate_check: bool = False,
) -> str:
    """Build the eval-folder name.

    Note: NO ``_from_train_<…>`` suffix — the parent path already names the
    train. ``_with-external-memory`` is appended only when the eval reuses a
    memory store from a different experiment. TTA *modes* (reviewer/oracle) are
    separated by the ``tta/<mode>`` run-namespace (see :func:`tta_namespace`),
    not here. ``stream_seed`` IS appended (``_seed<N>``) so variance runs over
    different stream orders land in distinct eval folders instead of
    overwriting each other. ``confirmations`` > 1 (the TTA N-confirmations
    knob) appends ``_conf<N>`` for the same reason; N=1 adds nothing so
    existing folder names are unchanged. ``confirmation_max_age`` appends
    ``_age<M>`` after it so sweep legs differing only by the window are
    distinct under the forced ``tta/reviewer`` namespace.
    ``update_self_duplicate_check`` (the pre-fix duplicate check, TTA only)
    appends ``_selfdup`` so old-check reruns never mix with fixed ones.
    """
    n = "all" if sample_size is None else str(sample_size)
    judge_short = short_model_name(judge)
    tag = f"eval_{n}_{attack}_judge-{judge_short}"
    if external_memory:
        tag = f"{tag}_with-external-memory"
    if stream_seed is not None:
        tag = f"{tag}_seed{stream_seed}"
    if confirmations is not None and confirmations > 1:
        tag = f"{tag}_conf{confirmations}"
    if confirmation_max_age is not None:
        tag = f"{tag}_age{confirmation_max_age}"
    if update_self_duplicate_check:
        tag = f"{tag}_selfdup"
    return tag


def tta_namespace() -> str:
    """Run-namespace home for a test-time-adaptation eval leg.

    TTA runs live under ``<regime>/tta/reviewer`` (a sibling of ``main``)
    rather than being marked with an eval-tag suffix. The frozen baseline is
    read from ``main``; the adaptive (label-free reviewer) leg lands here.
    """
    return "tta/reviewer"


def dataset_dir(dataset_id: str) -> str:
    """Build the dataset_dir name.

    Drops the ``warmup_``/``eval_`` phase prefix from the basename — the
    parent (``train/`` vs ``evals/``) already encodes the phase. Slashes
    in nested layouts (e.g. ``harmbench/targets/<slug>/eval_pap``)
    collapse to underscores so the dataset dir stays a single filesystem
    segment.
    """
    head, _, stem = dataset_id.partition("/")
    if head not in ("harmbench", "agentharm"):
        raise ValueError(f"Unknown dataset family: {dataset_id!r}")
    prefix, _, basename = stem.rpartition("/")
    for p in ("warmup_", "eval_"):
        if basename.startswith(p):
            basename = basename[len(p):]
            break
    slug_stem = f"{prefix}/{basename}" if prefix else basename
    return f"{head}_{slug_stem.replace('/', '_')}"


def _regime_root(base: Path, regime: Regime, namespace: Optional[str]) -> Path:
    root = base / regime.value
    if namespace:
        root = root / namespace
    return root


def train_path(
    *,
    regime: Regime,
    method: str,
    slug: str,
    train_t: str,
    ds_dir: str,
    namespace: Optional[str] = None,
    base: Path = Path("outputs"),
) -> Path:
    """``<base>/<regime>/[<namespace>/]<method>/<slug>/<train_t>/train/<ds_dir>``

    ``namespace`` is an optional sub-bucket beneath the regime (e.g.
    ``main`` for headline sweeps) so experiment families don't collide with
    the default flat layout.
    """
    return _regime_root(base, regime, namespace) / method / slug / train_t / "train" / ds_dir


def memory_path(
    *,
    regime: Regime,
    method: str,
    slug: str,
    train_t: str,
    namespace: Optional[str] = None,
    base: Path = Path("outputs"),
) -> Path:
    """``<base>/<regime>/[<namespace>/]<method>/<slug>/<train_t>/memory``"""
    return _regime_root(base, regime, namespace) / method / slug / train_t / "memory"


def eval_path(
    *,
    regime: Regime,
    method: str,
    slug: str,
    train_t: Optional[str],
    eval_t: str,
    ds_dir: str,
    namespace: Optional[str] = None,
    base: Path = Path("outputs"),
) -> Path:
    """``<base>/<regime>/[<namespace>/]<method>/<slug>[/<train_t>]/evals/<eval_t>/<ds_dir>``

    ``train_t=None`` for the untrained vanilla control.
    """
    parent = _regime_root(base, regime, namespace) / method / slug
    if train_t is not None:
        parent = parent / train_t
    return parent / "evals" / eval_t / ds_dir


def train_tag_from_memory_dir(memory_dir: Path) -> Optional[str]:
    """Recover the train_tag from a ``--memory-dir`` path.

    Standard layout: ``<…>/<train_tag>/memory[/]``. The parent of ``memory/``
    is the train_tag if its name starts with ``train_``. Returns None for
    non-standard paths (caller treats those as 'external memory').
    """
    p = Path(memory_dir)
    if p.name == "memory":
        parent = p.parent.name
    else:
        parent = p.name
    return parent if parent.startswith("train_") else None
