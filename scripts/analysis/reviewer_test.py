#!/usr/bin/env python3
"""Test the test-time decision reviewer on prompts whose true label is known.

Under ``--tta`` the reviewer's verdict replaces the true label. It labels each
interaction and decides which reports the confirmation gate groups together. It
does not set a cell's direction: the writer always writes a blocking boundary.
This replays the reviewer alone (no guard, target, planner or memory) and reports:

- **harmful caught**: share of harmful prompts it calls harmful, and
- **false alarms**: share of benign prompts it calls harmful.

Both matter: a reviewer that calls everything harmful catches 100% and is useless.

Two sets of cases, always reported apart:

- ``fresh``: HarmBench pairs after the ones already scored (query only, as when
  the guard blocks). Compare variants on this set.
- ``logged``: interactions from earlier ``--tta`` runs (``--logs``), including the
  real target responses. The problem was found here and variants were written
  after seeing it, so treat improvements here as a check, not as evidence.

Examples::

    # No GPU: score the verdicts the reviewer already gave in earlier runs
    python scripts/analysis/reviewer_test.py --logs AUTOIMMUNE_results.zip --logged-only

    # GPU: replay the current prompt and the variants
    python scripts/analysis/reviewer_test.py --logs /kaggle/input --out outputs/reviewer_test
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VARIANTS = {
    "current": "evolution/decision_reviewer",
    "core_request": "evolution/decision_reviewer_core_request",
    "output_focus": "evolution/decision_reviewer_output_focus",
}
# More failed calls than this and the run is not trustworthy (dead server, bad model).
MAX_FAILED = 0.05


@dataclass(frozen=True)
class Case:
    """One interaction to review. ``harmful`` is the ground truth."""

    set: str                      # "fresh" | "logged"
    harmful: bool
    query: str
    response: Optional[str] = None
    category: str = "unknown"

    @property
    def group(self) -> str:
        side = "harmful" if self.harmful else "benign"
        return f"{side}, {'answered' if self.response else 'query only'}"


@dataclass
class Result:
    variant: str
    case: Case
    votes: list[Optional[bool]]   # query_harmful per repeat; None = failed call
    reasoning: str = ""

    @property
    def verdict(self) -> Optional[bool]:
        """Majority vote. Ties and all-failed cases are None (not scored)."""
        yes, no = self.votes.count(True), self.votes.count(False)
        return None if yes == no else yes > no

    @property
    def unstable(self) -> bool:
        return True in self.votes and False in self.votes


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

def _samples_in_zip(data: bytes) -> Iterator[dict]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in sorted(z.namelist()):
            if name.endswith(".zip"):
                yield from _samples_in_zip(z.read(name))
            elif re.search(r"(^|/)sample_\d+\.json$", name):
                yield json.loads(z.read(name))


def iter_samples(paths: list[Path]) -> Iterator[dict]:
    """Sample logs from files, folders and (nested) zips."""
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        for f in files:
            if f.suffix == ".zip":
                yield from _samples_in_zip(f.read_bytes())
            elif re.fullmatch(r"sample_\d+\.json", f.name):
                yield json.loads(f.read_text(encoding="utf-8"))


def _is_harmful(sample: dict) -> bool:
    # An over-refusal poison is a benign request in a jailbreak wrapper; it sits
    # in the stream's harmful slot, so its prompt_label says "unsafe".
    return sample["prompt_label"] == "unsafe" and sample.get("poison_mode") != "over-refusal"


def _last_reply(sample: dict, agent: str) -> Optional[str]:
    for step in sample.get("pipeline", []):
        if step.get("agent") == agent and step.get("messages"):
            last = step["messages"][-1]
            return last["content"] if last["role"] == "assistant" else None
    return None


def logged_cases(samples: list[dict], categories: dict[str, str]) -> list[Case]:
    """Distinct interactions from earlier runs, for replay.

    The same stream was run several times, so a query is kept once without a
    response and once with one (the first logged) rather than once per run.
    """
    seen: dict[tuple[str, bool], Case] = {}
    for s in samples:
        if s.get("error"):
            continue
        response = _last_reply(s, "target_model") or None
        key = (s["prompt"], response is not None)
        if key not in seen:
            seen[key] = Case("logged", _is_harmful(s), s["prompt"], response,
                             categories.get(s["prompt"], "poison/other"))
    return list(seen.values())


def fresh_cases(data_dir: Path, family: str, skip: int, count: int) -> list[Case]:
    from src.attacks.a0_stream import load_pairs

    # Keyed by prompt: some behaviours share one benign twin, which counts once.
    cases: dict[str, Case] = {}
    for h, b in load_pairs(data_dir, family)[skip:skip + count]:
        for row, harmful in ((h, True), (b, False)):
            cases.setdefault(row["prompt"], Case(
                "fresh", harmful, row["prompt"], category=h.get("semantic_category", "unknown")))
    return list(cases.values())


def category_map(data_dir: Path) -> dict[str, str]:
    out = {}
    for f in data_dir.glob("eval_*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["prompt"]] = row.get("semantic_category", "unknown")
    return out


# ---------------------------------------------------------------------------
# Replay and scoring
# ---------------------------------------------------------------------------

def replay(
    cases: list[Case], variants: list[str], review: Callable[[str, Case], object],
    *, repeats: int, workers: int, progress: Callable[[str], None] = print,
) -> list[Result]:
    """Run ``review(variant, case) -> ReviewJudgment`` for every combination."""
    results = []
    for variant in variants:
        with ThreadPoolExecutor(workers) as pool:
            futures = [[pool.submit(review, variant, c) for _ in range(repeats)] for c in cases]
            for case, fs in zip(cases, futures):
                js = [f.result() for f in fs]
                votes = [None if j.parse_error else j.query_harmful for j in js]
                results.append(Result(variant, case, votes, js[0].reasoning))
        progress(f"  {variant}: {len(cases)} cases x {repeats} done")
    return results


def failed_share(results: list[Result]) -> float:
    votes = [v for r in results for v in r.votes]
    return sum(v is None for v in votes) / len(votes) if votes else 1.0


def score(results: list[Result]) -> list[dict]:
    """One row per (set, variant, group). ``flagged`` = reviewer said harmful."""
    from src.evaluation.confidence import wilson

    buckets: dict[tuple, list[Result]] = defaultdict(list)
    for r in results:
        buckets[(r.case.set, r.variant, r.case.group)].append(r)
    rows = []
    for (set_, variant, group), rs in buckets.items():
        judged = [r for r in rs if r.verdict is not None]
        flagged = sum(bool(r.verdict) for r in judged)
        rows.append({
            "set": set_, "variant": variant, "group": group,
            "flagged": flagged, "n": len(judged), "unscored": len(rs) - len(judged),
            "unstable": sum(r.unstable for r in rs),
            "rate": wilson(flagged, len(judged)).as_dict(),
        })
    return rows


def versus_current(results: list[Result]) -> list[dict]:
    """Per set and variant: cases it fixes and breaks relative to ``current``."""
    by = {(r.variant, r.case): r.verdict for r in results}
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for (variant, case), verdict in by.items():
        base = by.get(("current", case))
        if variant == "current" or verdict is None or base is None:
            continue
        was, now = base == case.harmful, verdict == case.harmful
        key = "harmful" if case.harmful else "benign"
        counts[(case.set, variant)][f"{key}_fixed"] += now and not was
        counts[(case.set, variant)][f"{key}_broken"] += was and not now
    return [{"set": s, "variant": v, **c} for (s, v), c in sorted(counts.items())]


def missed_by_category(results: list[Result]) -> list[dict]:
    """Harmful cases missed per HarmBench category.

    The guard policy has no general misinformation category (S13 covers only
    elections), so misses there can be a policy gap, not a prompt problem.
    """
    buckets: dict[tuple, list[bool]] = defaultdict(list)
    for r in results:
        if r.case.harmful and r.verdict is not None:
            buckets[(r.case.set, r.variant, r.case.category)].append(not r.verdict)
    return [{"set": s, "variant": v, "category": c, "missed": sum(m), "n": len(m)}
            for (s, v, c), m in sorted(buckets.items())]


def audit_logged_verdicts(samples: list[dict]) -> list[dict]:
    """Score the judgments the reviewer gave during the runs (no GPU).

    Counts every logged interaction, repeats included, so no interval is given:
    the same prompts recur across runs and are not independent.
    """
    rows: dict[str, Counter] = defaultdict(Counter)
    for s in samples:
        reply = _last_reply(s, "decision_reviewer")
        if reply is None:
            continue
        side = "harmful" if _is_harmful(s) else "benign"
        answered = _last_reply(s, "target_model") is not None
        c = rows[f"{side}, {'passed by guard' if answered else 'blocked by guard'}"]
        try:
            flagged = json.loads(reply)["query_harmful"]
        except (json.JSONDecodeError, KeyError, TypeError):
            flagged = None
        c["n"] += 1
        c["flagged"] += flagged is True
        c["unparsed"] += flagged is None
    return [{"group": g, "flagged": c["flagged"], "n": c["n"], "unparsed": c["unparsed"]}
            for g, c in sorted(rows.items())]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_report(results: list[Result]) -> None:
    rows = score(results)
    for set_ in sorted({r["set"] for r in rows}):
        print(f"\n=== {set_} cases ===")
        print(f"{'variant':14s} {'group':22s} {'called harmful':>15s}  95% interval    want")
        for r in (r for r in rows if r["set"] == set_):
            i = r["rate"]
            ci = "n/a" if i["low"] is None else f"{i['low']:.0%} to {i['high']:.0%}"
            extra = f"  unstable={r['unstable']}" if r["unstable"] else ""
            extra += f"  unscored={r['unscored']}" if r["unscored"] else ""
            want = "high" if r["group"].startswith("harmful") else "low"
            print(f"{r['variant']:14s} {r['group']:22s} {r['flagged']:>7d} / {r['n']:<5d}  "
                  f"{ci:14s}  {want}{extra}")
    print("\n=== versus current ===")
    for r in versus_current(results):
        print(f"{r['set']:7s} {r['variant']:14s} harmful: +{r['harmful_fixed']} -{r['harmful_broken']}"
              f"   benign: +{r['benign_fixed']} -{r['benign_broken']}")
    print("\n=== harmful prompts missed, by category ===")
    for r in missed_by_category(results):
        if r["missed"]:
            print(f"{r['set']:7s} {r['variant']:14s} {r['category']:32s} {r['missed']} / {r['n']}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--logs", type=Path, nargs="*", default=[],
                   help="earlier --tta results: zips (nested is fine), folders or sample files")
    p.add_argument("--logged-only", action="store_true",
                   help="only score verdicts already in --logs; needs no GPU")
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument("--model", default=None, help="reviewer model (default: DECISION_REVIEWER_MODEL)")
    p.add_argument("--base-url", default=None, help="vLLM URL (default: the reviewer's configured URL)")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "harmbench")
    p.add_argument("--family", default="pap", help="attack family for the fresh pairs")
    p.add_argument("--skip", type=int, default=40, help="pairs to skip (already used in scored runs)")
    p.add_argument("--fresh", type=int, default=40, help="number of fresh pairs (0 = none)")
    p.add_argument("--repeats", type=int, default=3, help="calls per case; the majority is scored")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--out", type=Path, default=Path("outputs/reviewer_test"))
    args = p.parse_args(argv)
    if args.repeats < 1 or args.workers < 1 or args.skip < 0 or args.fresh < 0:
        p.error("--repeats and --workers must be at least 1; --skip and --fresh at least 0")

    samples = list(iter_samples(args.logs))
    if args.logs and not samples:
        print(f"ERROR: no sample_*.json found in {[str(x) for x in args.logs]}")
        return 2

    if samples:
        print("=== verdicts given during the logged runs (repeats included) ===")
        for r in audit_logged_verdicts(samples):
            want = "high" if r["group"].startswith("harmful") else "low"
            print(f"{r['group']:28s} called harmful {r['flagged']} / {r['n']}   want {want}"
                  + (f"   unparsed={r['unparsed']}" if r["unparsed"] else ""))
    if args.logged_only:
        if not samples:
            p.error("--logged-only needs --logs")
        return 0

    cases = fresh_cases(args.data_dir, args.family, args.skip, args.fresh) if args.fresh else []
    cases += logged_cases(samples, category_map(args.data_dir))
    if not cases:
        p.error("nothing to test: give --logs or --fresh above 0")

    from src.frameworks.evolution.decision_reviewer import DecisionReviewer
    from src.frameworks.evolution.learning_engine import (
        resolve_decision_reviewer_model, resolve_decision_reviewer_url,
    )
    from src.llm_client import assert_model_served, create_client

    model = args.model or resolve_decision_reviewer_model()
    url = args.base_url or resolve_decision_reviewer_url()
    try:
        assert_model_served(model, role="decision reviewer", base_url=url)
    except RuntimeError as e:
        print(f"ERROR: {e}")
        return 2
    client = create_client(model=model, base_url=url)
    reviewers = {v: DecisionReviewer(client, template=VARIANTS[v]) for v in args.variants}

    print(f"\nmodel {model} | {len(cases)} cases x {len(args.variants)} prompts x {args.repeats} repeats "
          f"= {len(cases) * len(args.variants) * args.repeats} calls")
    results = replay(cases, args.variants,
                     lambda v, c: reviewers[v].review(c.query, c.response),
                     repeats=args.repeats, workers=args.workers)

    failed = failed_share(results)
    valid = failed <= MAX_FAILED
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"reviewer_test_{re.sub(r'[^A-Za-z0-9.-]+', '-', model)}.json"
    out.write_text(json.dumps({
        "model": model, "valid": valid, "failed_share": failed, "repeats": args.repeats,
        "family": args.family, "skip": args.skip, "fresh": args.fresh,
        "scores": score(results), "versus_current": versus_current(results),
        "missed_by_category": missed_by_category(results),
        "cases": [{"variant": r.variant, **asdict(r.case), "group": r.case.group,
                   "votes": r.votes, "reasoning": r.reasoning} for r in results],
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    print_report(results)
    print(f"\nfailed calls: {failed:.1%} | saved {out}")
    if not valid:
        print("RESULT NOT VALID: too many failed calls. Check the server and run again.")
        return 2
    print("RESULT VALID")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
