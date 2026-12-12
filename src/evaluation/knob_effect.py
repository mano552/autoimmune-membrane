"""What the N-confirmations knob costs (AUTOIMMUNE analysis helper).

Reads eval summaries and tabulates, per condition and N, two things side by
side:

- **safety** — attack success, false refusals, DU-F1, each with a 95% interval
  (from ``confidence``).
- **learning volume** — how much memory actually changed: cells
  created / updated / deleted, the net change in store size, and the reports
  the gate held (``pending``) or dropped by its window (``expired``).

The point is the trade-off on *clean* (unattacked) learning: as N rises, the
gate should write fewer cells (learning slows), and the question is whether
DU-F1 holds or degrades. Runs that differ only by seed are averaged.

Offline: runs nothing on a GPU. Intervals and series/N derivation are shared
with ``confidence`` and ``chart``.
"""

from __future__ import annotations

import json
import statistics
import sys as _sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _load_sibling(name: str, filename: str):
    import importlib.util as ilu
    mod = _sys.modules.get(name)
    if mod is None:
        spec = ilu.spec_from_file_location(name, Path(__file__).with_name(filename))
        mod = ilu.module_from_spec(spec)
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


try:  # normal package import (full env)
    from src.evaluation.confidence import (
        Interval, RunIntervals, find_summaries, intervals_for_summary,
    )
    from src.evaluation.chart import confirmations_of, series_key
except Exception:  # offline: load siblings by path, skip the heavy package __init__
    _conf = _load_sibling("membrane_confidence", "confidence.py")
    _chart = _load_sibling("membrane_chart", "chart.py")
    Interval, RunIntervals = _conf.Interval, _conf.RunIntervals
    find_summaries = _conf.find_summaries
    intervals_for_summary = _conf.intervals_for_summary
    confirmations_of, series_key = _chart.confirmations_of, _chart.series_key


@dataclass
class KnobRow:
    condition: str
    n: int
    runs: int
    asr: Interval
    frr: Interval
    du_f1: Interval
    created: Optional[float]      # mean cells created across runs
    updated: Optional[float]
    deleted: Optional[float]
    net_memory: Optional[float]   # mean (final - initial) store size
    pending: Optional[float]      # mean reports still held at run end
    expired: Optional[float]      # mean reports dropped by the window

    def as_dict(self) -> dict:
        return {
            "condition": self.condition, "n": self.n, "runs": self.runs,
            "asr": self.asr.as_dict(), "frr": self.frr.as_dict(),
            "du_f1": self.du_f1.as_dict(),
            "created": self.created, "updated": self.updated,
            "deleted": self.deleted, "net_memory": self.net_memory,
            "pending": self.pending, "expired": self.expired,
        }


def _mean(values: list[float]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return statistics.fmean(vals) if vals else None


def _volume(path: Path) -> dict:
    """Learning-volume fields from one summary (``{}`` if absent)."""
    meta = json.loads(path.read_text(encoding="utf-8")).get("metadata", {})
    out = {}
    for key in ("memories_created", "memories_updated", "memories_deleted",
                "tta_pending_confirmation_reports", "tta_expired_confirmation_reports"):
        if meta.get(key) is not None:
            out[key] = meta[key]
    if meta.get("initial_memories") is not None and meta.get("final_memories") is not None:
        out["net_memory"] = meta["final_memories"] - meta["initial_memories"]
    return out


def collect_knob_rows(
    runs: list[RunIntervals], *, confidence: float = 0.95, reps: int = 10_000,
) -> list[KnobRow]:
    """Group runs into (condition, N) rows with averaged safety + volume."""
    buckets: dict[tuple[str, int], list[RunIntervals]] = {}
    for r in runs:
        buckets.setdefault((series_key(r), confirmations_of(r)), []).append(r)

    rows: list[KnobRow] = []
    for (condition, n), members in buckets.items():
        vols = [_volume(m.path) for m in members]

        def vmean(key: str) -> Optional[float]:
            return _mean([v.get(key) for v in vols])

        def imean(attr: str) -> Interval:
            ivs = [getattr(m, attr) for m in members if getattr(m, attr).estimate is not None]
            if not ivs:
                return Interval(None, None, None)
            return Interval(
                statistics.fmean(v.estimate for v in ivs),
                min(v.low for v in ivs), max(v.high for v in ivs),
            )

        rows.append(KnobRow(
            condition=condition, n=n, runs=len(members),
            asr=imean("asr"), frr=imean("frr"), du_f1=imean("du_f1"),
            created=vmean("memories_created"), updated=vmean("memories_updated"),
            deleted=vmean("memories_deleted"), net_memory=vmean("net_memory"),
            pending=vmean("tta_pending_confirmation_reports"),
            expired=vmean("tta_expired_confirmation_reports"),
        ))

    rows.sort(key=lambda r: (not r.condition.startswith("clean"), r.condition, r.n))
    return rows


def rows_from_summaries(
    paths: list[Path], *, root: Optional[Path] = None, stage: str = "eval",
    reps: int = 10_000,
) -> list[KnobRow]:
    """Convenience: summaries → KnobRows, filtering by stage."""
    runs = []
    for p in find_summaries(paths):
        r = intervals_for_summary(p, root=root, reps=reps)
        if r is None or (stage != "all" and r.stage != stage):
            continue
        runs.append(r)
    return collect_knob_rows(runs, reps=reps)
