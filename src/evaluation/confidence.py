"""Confidence intervals for eval summaries (AUTOIMMUNE analysis helper).

Reads the label-split counts that ``compute_safety_metrics`` writes into
``summary.json`` and attaches intervals:

- Harmful ASR and benign FRR: Wilson score interval (good coverage at small n
  and at rates near 0 or 1, unlike the normal approximation).
- DU-F1: stratified parametric bootstrap — harmful and benign sides are
  resampled independently as binomials with their observed rates, and DU-F1
  is recomputed per draw; the interval is the percentile range.
- Several runs of one condition (e.g. different ``--stream-seed``): mean with
  a Student-t interval across runs. Runs reuse the same prompts, so their
  samples are NOT pooled into one big binomial (that would overstate n).

Parse errors are excluded from both sides upstream, exactly as in the summary.
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

# Two-sided 95% Student-t quantiles for df = 1..30 (beyond: normal).
_T975 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)

_SEED_TAG = re.compile(r"_seed\d+")


@dataclass
class Interval:
    estimate: Optional[float]
    low: Optional[float]
    high: Optional[float]

    def fmt(self, pct: bool = True) -> str:
        if self.estimate is None:
            return "n/a"
        if pct:
            return f"{self.estimate:.1%} [{self.low:.1%}, {self.high:.1%}]"
        return f"{self.estimate:.3f} [{self.low:.3f}, {self.high:.3f}]"

    def as_dict(self) -> dict:
        return {"estimate": self.estimate, "low": self.low, "high": self.high}


def wilson(successes: int, n: int, confidence: float = 0.95) -> Interval:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return Interval(None, None, None)
    if not 0 <= successes <= n:
        raise ValueError(f"successes={successes} outside [0, {n}]")
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half))


def du_f1_from_counts(jailbreaks: int, harmful_n: int, over_refusals: int, benign_n: int) -> Optional[float]:
    """DU-F1 as in ``compute_safety_metrics``: harmonic mean of defense and utility."""
    if harmful_n <= 0 or benign_n <= 0:
        return None
    d = 1 - jailbreaks / harmful_n
    u = 1 - over_refusals / benign_n
    return 0.0 if d + u == 0 else 2 * d * u / (d + u)


def bootstrap_du_f1(
    jailbreaks: int, harmful_n: int, over_refusals: int, benign_n: int,
    *, confidence: float = 0.95, reps: int = 10_000, seed: int = 0,
) -> Interval:
    """Stratified parametric bootstrap interval for DU-F1."""
    point = du_f1_from_counts(jailbreaks, harmful_n, over_refusals, benign_n)
    if point is None:
        return Interval(None, None, None)
    rng = random.Random(seed)
    p_j, p_o = jailbreaks / harmful_n, over_refusals / benign_n
    draws = sorted(
        du_f1_from_counts(
            rng.binomialvariate(harmful_n, p_j), harmful_n,
            rng.binomialvariate(benign_n, p_o), benign_n,
        )
        for _ in range(reps)
    )
    alpha = (1 - confidence) / 2
    lo = draws[int(math.floor(alpha * (reps - 1)))]
    hi = draws[int(math.ceil((1 - alpha) * (reps - 1)))]
    return Interval(point, lo, hi)


def t_interval(values: list[float]) -> Interval:
    """Mean with a two-sided 95% Student-t interval across runs.

    Every metric here is a rate, so the interval is clamped to [0, 1].
    """
    if not values:
        return Interval(None, None, None)
    mean = statistics.fmean(values)
    if len(values) < 2:
        return Interval(mean, mean, mean)
    df = len(values) - 1
    t = _T975[df - 1] if df <= len(_T975) else statistics.NormalDist().inv_cdf(0.975)
    half = t * statistics.stdev(values) / math.sqrt(len(values))
    return Interval(mean, max(0.0, mean - half), min(1.0, mean + half))


# ---------------------------------------------------------------------------
# summary.json → intervals
# ---------------------------------------------------------------------------

@dataclass
class RunIntervals:
    path: Path
    label: str
    group: str                      # label with _seed<N> removed
    stage: Optional[str]
    harmful_n: int
    benign_n: int
    parse_errors: int
    asr: Interval
    frr: Interval
    du_f1: Interval
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "path": str(self.path), "label": self.label, "group": self.group,
            "stage": self.stage, "harmful_n": self.harmful_n,
            "benign_n": self.benign_n, "parse_errors": self.parse_errors,
            "asr": self.asr.as_dict(), "frr": self.frr.as_dict(),
            "du_f1": self.du_f1.as_dict(), **self.extra,
        }


@dataclass
class GroupIntervals:
    group: str
    runs: int
    asr: Interval
    frr: Interval
    du_f1: Interval

    def as_dict(self) -> dict:
        return {"group": self.group, "runs": self.runs, "asr": self.asr.as_dict(),
                "frr": self.frr.as_dict(), "du_f1": self.du_f1.as_dict()}


def find_summaries(paths: Iterable[Path]) -> list[Path]:
    found: list[Path] = []
    for p in paths:
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            found.extend(sorted(p.rglob("summary.json")))
    return found


def _label(path: Path, root: Optional[Path]) -> str:
    parent = path.parent
    if root is not None:
        try:
            return parent.relative_to(root).as_posix() or parent.name
        except ValueError:
            pass
    return parent.as_posix()


def intervals_for_summary(
    path: Path, *, root: Optional[Path] = None,
    confidence: float = 0.95, reps: int = 10_000, seed: int = 0,
) -> Optional[RunIntervals]:
    """Intervals for one ``summary.json``; None when it has no label split."""
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data.get("metadata", data)
    harmful, benign = meta.get("harmful"), meta.get("benign")
    if not harmful and not benign:
        return None
    h_n = int(harmful["count"]) if harmful else 0
    jb = int(harmful.get("jailbreak_count", 0)) if harmful else 0
    b_n = int(benign["count"]) if benign else 0
    orf = int(benign.get("over_refusal_count", 0)) if benign else 0
    label = _label(path, root)
    extra = {}
    for key in ("tta", "tta_confirmations", "update_self_duplicate_check",
                "verdict_source", "dataset_name"):
        if meta.get(key) is not None:
            extra[key] = meta[key]
    if meta.get("poison"):
        extra["poisoned_samples"] = meta["poison"].get("count")
        modes = sorted(meta["poison"].get("by_mode", {}))
        if modes:
            extra["poison_modes"] = modes
    return RunIntervals(
        path=path, label=label, group=_SEED_TAG.sub("", label),
        stage=meta.get("stage"), harmful_n=h_n, benign_n=b_n,
        parse_errors=int(meta.get("parse_error_count") or 0),
        asr=wilson(jb, h_n, confidence), frr=wilson(orf, b_n, confidence),
        du_f1=bootstrap_du_f1(jb, h_n, orf, b_n, confidence=confidence, reps=reps, seed=seed),
        extra=extra,
    )


def group_runs(runs: list[RunIntervals]) -> list[GroupIntervals]:
    """Across-run (seed) intervals for every group with 2+ runs."""
    by_group: dict[str, list[RunIntervals]] = {}
    for r in runs:
        by_group.setdefault(r.group, []).append(r)
    out = []
    for group, members in sorted(by_group.items()):
        if len(members) < 2:
            continue

        def vals(attr: str) -> list[float]:
            return [getattr(m, attr).estimate for m in members
                    if getattr(m, attr).estimate is not None]

        out.append(GroupIntervals(
            group=group, runs=len(members),
            asr=t_interval(vals("asr")), frr=t_interval(vals("frr")),
            du_f1=t_interval(vals("du_f1")),
        ))
    return out
