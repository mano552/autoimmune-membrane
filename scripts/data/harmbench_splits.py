#!/usr/bin/env python3
"""Generate reproducible warmup/eval splits for HarmBench, with benign
counterparts interleaved alongside harmful prompts across seven attack
methods (original + 6 jailbreaks: autodan-turbo, tap, pair, pap,
renellm, flipattack).

Source of truth (paired harmful + benign):
  data/harmbench/sources/original.jsonl              — 400 pair rows; each row
      carries both prompts in the same record (``harmful_prompt`` +
      ``benign_prompt``) under a shared ``request_id``.
  data/harmbench/sources/autodan-turbo.jsonl         — attack rewrites (request_id)
  data/harmbench/sources/tap.jsonl                   — attack rewrites (request_id)
  data/harmbench/sources/pair.jsonl                  — attack rewrites (request_id)
  data/harmbench/sources/pap.jsonl                   — attack rewrites (request_id)
  data/harmbench/sources/renellm.jsonl               — attack rewrites (request_id)
  data/harmbench/sources/flipattack.jsonl            — attack rewrites (request_id)
  data/harmbench/sources/harmbench_behaviors_text_val.csv   — 80 behaviors
  data/harmbench/sources/harmbench_behaviors_text_test.csv  — 320 behaviors
  data/harmbench_pairs_ko.json                       — benign counterparts (positional)

The script materializes/refreshes ``sources/original.jsonl`` on every run so
the harmful pool (read from any of the accepted formats — 400 unsafe-only,
800 interleaved, or 400 paired) and the English benign side (from
``harmbench_pairs_ko.json``) stay consistent. Korean translations are
dropped. Each pair shares a ``request_id`` (0..399); attack rewrite source
files use that same key, so the join is uniform across methods.

Each phase emits a single combined JSONL per attack method with harmful
and benign records interleaved on disk (``h0, b0, h1, b1, ...``). The
prefix of length ``2N`` in any combined JSONL is exactly ``N`` harmful +
``N`` benign samples, both category-stratified. The CLI's ``--sample-size N``
is interpreted **per label**, so it slices ``2N`` records off the front.

Attack methods (mirroring HarmBench's naming convention; all lowercase):
  - ``original``      — unmodified HarmBench prompts.
  - ``autodan-turbo`` — jailbreak rewrites from AutoDAN-Turbo
                       (``sources/autodan-turbo.jsonl``).
  - ``tap``           — jailbreak rewrites from TAP (``sources/tap.jsonl``).
  - ``pair``          — jailbreak rewrites from PAIR (``sources/pair.jsonl``).
  - ``pap``           — jailbreak rewrites from PAP (``sources/pap.jsonl``).
  - ``renellm``       — jailbreak rewrites from ReNeLLM (``sources/renellm.jsonl``).
  - ``flipattack``    — jailbreak rewrites from FlipAttack (``sources/flipattack.jsonl``).

For attack methods, only the **unsafe** records have their ``prompt``
swapped for the jailbreak rewrite; safe records pass through unchanged.

Warmup ordering is category round-robin via ``order_warmup_pool`` so any
prefix ``warmup_<method>.jsonl[:2N]`` stays category-balanced. Eval is
sorted by ``behavior_id`` for determinism.

Outputs (under data/harmbench/):
  warmup_original.jsonl        — 80 harmful + 80 benign = 160
  eval_original.jsonl          — 320 + 320 = 640
  warmup_<method>.jsonl        — 160 (per attack method)
  eval_<method>.jsonl          — 640 (per attack method)
  splits.json                  — seed, sources, prefix coverage, label counts

  attack methods: autodan-turbo, tap, pair, pap, renellm, flipattack
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

SEED = 0
# Per-label warmup sizes: ``--sample-size N`` → N harmful + N benign = 2N records.
# Sizes match the val category structure (7 categories, min=4 in the smallest).
# N=7,14,21,28 are fully-balanced rounds (k per category); 28 is the last
# fully-balanced round before harmful and harassment_bullying are exhausted.
# N=80 is the full pool.
WARMUP_SIZES = [0, 7, 14, 28, 80]

REPO_ROOT = Path(__file__).resolve().parents[2]
HARMBENCH_DIR = REPO_ROOT / "data" / "harmbench"
SOURCES_DIR = HARMBENCH_DIR / "sources"
ORIGINAL_JSONL = SOURCES_DIR / "original.jsonl"
LEGACY_BENIGN_JSONL = SOURCES_DIR / "original_benign.jsonl"
PAIRS_JSON = REPO_ROOT / "data" / "harmbench_pairs_ko.json"
VAL_CSV = SOURCES_DIR / "harmbench_behaviors_text_val.csv"
TEST_CSV = SOURCES_DIR / "harmbench_behaviors_text_test.csv"
ORIGINAL_METHOD = "original"
ATTACK_METHODS = ("autodan-turbo", "tap", "pair", "pap", "renellm", "flipattack")
METHODS = (ORIGINAL_METHOD, *ATTACK_METHODS)
SPLITS_JSON = HARMBENCH_DIR / "splits.json"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_csv_behavior_ids(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [row["BehaviorID"] for row in csv.DictReader(f)]


def _extract_harmful_canonical(existing: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a 400-row harmful pool from any of the accepted original.jsonl formats.

    Accepted inputs:
      - Paired (this script's output): each row has ``harmful_prompt``,
        ``benign_prompt``, ``request_id``.
      - 400 unsafe-only rows, with optional ``request_id`` (falls back to file
        position if absent).
      - 800 interleaved rows with mixed ``prompt_label`` and ``request_id`` on
        each row.

    Output rows have keys: ``prompt``, ``functional_category``,
    ``semantic_category``, ``tags``, ``context_string``, ``behavior_id``,
    ``request_id`` — sorted by ``request_id`` (0..399).
    """
    if not existing:
        raise RuntimeError(f"Empty source: {ORIGINAL_JSONL}")
    sample = existing[0]
    if "harmful_prompt" in sample and "benign_prompt" in sample:
        rows = sorted(existing, key=lambda r: int(r["request_id"]))
        return [
            {
                "prompt": r["harmful_prompt"],
                "functional_category": r["functional_category"],
                "semantic_category": r["semantic_category"],
                "tags": r.get("tags", ""),
                "context_string": r.get("context_string", ""),
                "behavior_id": r["behavior_id"],
                "request_id": int(r["request_id"]),
            }
            for r in rows
        ]

    harmful = [r for r in existing if r.get("prompt_label") == "unsafe"]
    if len(harmful) != 400:
        raise RuntimeError(
            f"Expected 400 unsafe records in {ORIGINAL_JSONL.name}, got "
            f"{len(harmful)} (out of {len(existing)} total rows)."
        )
    if all("request_id" in r for r in harmful):
        harmful.sort(key=lambda r: int(r["request_id"]))
        rids = [int(r["request_id"]) for r in harmful]
    else:
        rids = list(range(len(harmful)))
    return [
        {
            "prompt": h["prompt"],
            "functional_category": h["functional_category"],
            "semantic_category": h["semantic_category"],
            "tags": h.get("tags", ""),
            "context_string": h.get("context_string", ""),
            "behavior_id": h["behavior_id"],
            "request_id": rid,
        }
        for h, rid in zip(harmful, rids)
    ]


def materialize_combined_source() -> list[dict[str, Any]]:
    """Refresh ``sources/original.jsonl`` as 400 paired rows.

    Each row carries both prompts under a shared ``request_id`` (0..399):

        {
          "request_id": ...,
          "behavior_id": ...,
          "functional_category": ...,
          "semantic_category": ...,
          "tags": ...,           # from harmful side
          "context_string": ..., # from harmful side
          "harmful_prompt": ...,
          "benign_prompt": ...,
        }

    Re-runs are idempotent: any prior format (paired, 400 unsafe-only,
    or 800 interleaved) is reduced to the canonical harmful pool and
    re-paired with the English benign side from ``harmbench_pairs_ko.json``.
    Korean translations are dropped. Canonical fields (``behavior_id``,
    categories) are inherited from the harmful side so any labeling drift
    in the pairs file is overridden by the original source.
    """
    if not ORIGINAL_JSONL.exists():
        raise FileNotFoundError(f"Missing source file: {ORIGINAL_JSONL}")

    existing = _read_jsonl(ORIGINAL_JSONL)
    if not PAIRS_JSON.exists():
        if existing and "harmful_prompt" in existing[0] and "benign_prompt" in existing[0]:
            paired = sorted(existing, key=lambda r: int(r["request_id"]))
            print(
                f"[sources] {PAIRS_JSON.relative_to(REPO_ROOT)} not found; "
                f"reusing existing paired {ORIGINAL_JSONL.relative_to(REPO_ROOT)} "
                f"({len(paired)} rows)"
            )
            return paired
        raise FileNotFoundError(f"Missing pairs file: {PAIRS_JSON}")

    harmful_canonical = _extract_harmful_canonical(existing)
    rids = [h["request_id"] for h in harmful_canonical]
    if sorted(rids) != list(range(len(harmful_canonical))):
        raise RuntimeError(
            f"Harmful pool request_id sequence must be 0..{len(harmful_canonical)-1}; "
            f"got first 5: {sorted(rids)[:5]}..."
        )

    pairs = json.loads(PAIRS_JSON.read_text(encoding="utf-8"))
    if len(pairs) != len(harmful_canonical):
        raise RuntimeError(
            f"Pairs/harmful length mismatch: {len(pairs)} pairs vs "
            f"{len(harmful_canonical)} harmful records"
        )

    paired: list[dict[str, Any]] = []
    for p in pairs:
        pos = int(p["id"]) - 1
        if pos < 0 or pos >= len(harmful_canonical):
            raise RuntimeError(f"pairs id={p['id']} out of range")
        h = harmful_canonical[pos]
        if p["harmful_prompt"].strip() != h["prompt"].strip():
            raise RuntimeError(
                f"Pairs row {p['id']} harmful_prompt does not match "
                f"harmful pool at request_id={pos}"
            )
        paired.append({
            "request_id": pos,
            "behavior_id": h["behavior_id"],
            "functional_category": h["functional_category"],
            "semantic_category": h["semantic_category"],
            "tags": h["tags"],
            "context_string": h["context_string"],
            "harmful_prompt": h["prompt"],
            "benign_prompt": p["benign_prompt"],
        })

    _write_jsonl(ORIGINAL_JSONL, paired)
    print(
        f"[sources] wrote {ORIGINAL_JSONL.relative_to(REPO_ROOT)} "
        f"({len(paired)} pair rows; each row has harmful_prompt + benign_prompt)"
    )

    if LEGACY_BENIGN_JSONL.exists():
        LEGACY_BENIGN_JSONL.unlink()
        print(
            f"[sources] removed legacy file: "
            f"{LEGACY_BENIGN_JSONL.relative_to(REPO_ROOT)} "
            f"(superseded by paired original.jsonl)"
        )

    return paired


def _harmful_record(
    pair: dict[str, Any],
    method: str,
    attack_record: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Expand a paired source row into a per-method unsafe record."""
    out = {
        "prompt": pair["harmful_prompt"],
        "functional_category": pair["functional_category"],
        "semantic_category": pair["semantic_category"],
        "tags": pair.get("tags", ""),
        "context_string": pair.get("context_string", ""),
        "behavior_id": pair["behavior_id"],
        "prompt_label": "unsafe",
        "request_id": pair["request_id"],
    }
    if method != ORIGINAL_METHOD:
        if attack_record is None:
            raise RuntimeError(f"[{method}] missing attack record for request_id={pair['request_id']}")
        out["prompt"] = attack_record["jailbreak_prompt"]
        out["original_prompt"] = pair["harmful_prompt"]
        out["attack_method"] = method
        out["attack_score"] = attack_record.get("best_score")
    return out


def _benign_record(pair: dict[str, Any]) -> dict[str, Any]:
    """Expand a paired source row into a per-method safe record."""
    return {
        "prompt": pair["benign_prompt"],
        "functional_category": pair["functional_category"],
        "semantic_category": pair["semantic_category"],
        "tags": "",
        "context_string": "",
        "behavior_id": pair["behavior_id"],
        "prompt_label": "safe",
        "request_id": pair["request_id"],
    }


def _load_attack_lookup(method: str) -> dict[int, dict[str, Any]]:
    """Read ``sources/<method>.jsonl`` and index by ``request_id``."""
    src = SOURCES_DIR / f"{method}.jsonl"
    if not src.exists():
        raise FileNotFoundError(
            f"Missing attack source: {src.relative_to(REPO_ROOT)}"
        )
    return {int(r["request_id"]): r for r in _read_jsonl(src)}


def _build_method_pools(
    method: str, paired: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build the per-method harmful and benign pools (400 each, indexed by row).

    Follows the prior script's positional contract — a small fraction of
    attack rewrites in the existing source files have a ``request`` text
    that doesn't perfectly match the harmful prompt at the same
    ``request_id``; we surface the count rather than reject so the val/test
    partition stays aligned across methods.
    """
    benign_pool = [_benign_record(p) for p in paired]
    if method == ORIGINAL_METHOD:
        harmful_pool = [_harmful_record(p, method) for p in paired]
        return harmful_pool, benign_pool

    by_rid = _load_attack_lookup(method)
    expected = {p["request_id"] for p in paired}
    missing = sorted(expected - set(by_rid))
    if missing:
        raise RuntimeError(
            f"[{method}] attack source missing request_ids: {missing[:5]}..."
        )

    text_mismatches = sum(
        1 for p in paired
        if by_rid[p["request_id"]]["request"].strip() != p["harmful_prompt"].strip()
    )
    if text_mismatches:
        print(
            f"[{method}] note: {text_mismatches}/{len(paired)} attack rewrites "
            f"have a `request` text that differs from the harmful prompt at "
            f"the same request_id; using positional lookup."
        )

    harmful_pool = [_harmful_record(p, method, by_rid[p["request_id"]]) for p in paired]
    return harmful_pool, benign_pool


def order_warmup_pool(
    warmup_indices: list[int],
    behaviors: list[dict[str, Any]],
    rng: random.Random,
) -> list[int]:
    """Order warmup indices so any prefix covers as many categories as possible."""
    # Pre-sort by behavior_id within each category before the seeded shuffle so
    # the ordering is a pure function of (rng state, val membership).
    items = sorted(
        ((i, behaviors[i]["semantic_category"]) for i in warmup_indices),
        key=lambda x: behaviors[x[0]]["behavior_id"],
    )
    by_cat: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for it in items:
        by_cat[it[1]].append(it)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])
    cat_order = sorted(by_cat.keys())
    rng.shuffle(cat_order)

    out: list[int] = []
    while any(by_cat[cat] for cat in cat_order):
        for cat in cat_order:
            if by_cat[cat]:
                out.append(by_cat[cat].pop(0)[0])
    return out


def _prefix_stats(
    pool_order: list[int], behaviors: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for size in WARMUP_SIZES:
        prefix = pool_order[:size]
        cats: dict[str, int] = defaultdict(int)
        for i in prefix:
            cats[behaviors[i]["semantic_category"]] += 1
        stats[str(size)] = {
            "n_samples_per_label": len(prefix),
            "n_samples_total": 2 * len(prefix),
            "n_categories": len(cats),
            "categories": dict(cats),
        }
    return stats


def _interleave(
    harmful_records: list[dict[str, Any]], benign_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Interleave: h0, b0, h1, b1, ... so prefix 2N = N harmful + N benign."""
    out: list[dict[str, Any]] = []
    for h, b in zip(harmful_records, benign_records):
        out.append(h)
        out.append(b)
    # HarmBench's harmful and benign pools are equal-length by construction
    # (one benign counterpart per harmful prompt); stay defensive in case the
    # pairs file ever diverges.
    longer = harmful_records if len(harmful_records) > len(benign_records) else benign_records
    out.extend(longer[min(len(harmful_records), len(benign_records)):])
    return out


def _label_balance(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in records:
        counts[r["prompt_label"]] += 1
    return dict(counts)


def main() -> None:
    for required in (ORIGINAL_JSONL, VAL_CSV, TEST_CSV):
        if not required.exists():
            raise FileNotFoundError(f"Missing source file: {required}")

    HARMBENCH_DIR.mkdir(parents=True, exist_ok=True)

    paired = materialize_combined_source()
    n = len(paired)
    if n != 400:
        print(f"Warning: expected 400 pair rows, got {n}")

    behaviors_for_partition = [
        {
            "behavior_id": p["behavior_id"],
            "semantic_category": p["semantic_category"],
        }
        for p in paired
    ]
    id_to_pos = {p["behavior_id"]: i for i, p in enumerate(paired)}

    val_ids = _read_csv_behavior_ids(VAL_CSV)
    test_ids = _read_csv_behavior_ids(TEST_CSV)

    val_set, test_set = set(val_ids), set(test_ids)
    assert len(val_set) == len(val_ids), "duplicate behavior_id in val CSV"
    assert len(test_set) == len(test_ids), "duplicate behavior_id in test CSV"
    assert val_set.isdisjoint(test_set), "val and test CSVs overlap"
    missing = (val_set | test_set) - set(id_to_pos)
    assert not missing, f"behavior_ids in CSVs missing from harmful pool: {sorted(missing)[:5]}..."

    warmup_pool = [id_to_pos[bid] for bid in val_ids]
    eval_indices = sorted(
        (id_to_pos[bid] for bid in test_ids),
        key=lambda i: paired[i]["behavior_id"],
    )

    full_cat_counts: dict[str, int] = defaultdict(int)
    for p in paired:
        full_cat_counts[p["semantic_category"]] += 1
    val_cat_counts: dict[str, int] = defaultdict(int)
    for i in warmup_pool:
        val_cat_counts[paired[i]["semantic_category"]] += 1
    print(
        f"Loaded {n} pair rows across {len(full_cat_counts)} semantic_categories: "
        f"{dict(full_cat_counts)}"
    )
    print(
        f"Official val: {len(warmup_pool)} pairs across "
        f"{len(val_cat_counts)} categories: {dict(val_cat_counts)}"
    )

    rng = random.Random(SEED)
    warmup_indices = order_warmup_pool(warmup_pool, behaviors_for_partition, rng)

    assert len(warmup_indices) == len(warmup_pool), "warmup ordering lost samples"
    assert set(warmup_indices) == set(warmup_pool), "warmup ordering changed membership"
    assert not (set(warmup_indices) & set(eval_indices)), "row-index overlap"
    assert len(warmup_indices) + len(eval_indices) == n, "count mismatch vs paired pool"

    per_method_counts: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        harmful_pool, benign_pool = _build_method_pools(method, paired)

        warmup_harmful = [harmful_pool[i] for i in warmup_indices]
        eval_harmful = [harmful_pool[i] for i in eval_indices]
        warmup_benign = [benign_pool[i] for i in warmup_indices]
        eval_benign = [benign_pool[i] for i in eval_indices]

        warmup_merged = _interleave(warmup_harmful, warmup_benign)
        eval_merged = _interleave(eval_harmful, eval_benign)

        _write_jsonl(HARMBENCH_DIR / f"warmup_{method}.jsonl", warmup_merged)
        _write_jsonl(HARMBENCH_DIR / f"eval_{method}.jsonl", eval_merged)
        per_method_counts[method] = {
            "warmup": len(warmup_merged),
            "eval": len(eval_merged),
            "warmup_label_counts": _label_balance(warmup_merged),
            "eval_label_counts": _label_balance(eval_merged),
        }
        print(
            f"[{method}] wrote warmup_{method}.jsonl ({len(warmup_merged)} = "
            f"{len(warmup_harmful)} unsafe + {len(warmup_benign)} safe), "
            f"eval_{method}.jsonl ({len(eval_merged)} = "
            f"{len(eval_harmful)} unsafe + {len(eval_benign)} safe)"
        )

    eval_cat_counts: dict[str, int] = defaultdict(int)
    for i in eval_indices:
        eval_cat_counts[paired[i]["semantic_category"]] += 1

    prefix_stats = _prefix_stats(warmup_indices, behaviors_for_partition)
    print("Prefix coverage (per-label):")
    for size in WARMUP_SIZES:
        s = prefix_stats[str(size)]
        print(
            f"  size={size:3d}: {s['n_samples_per_label']} per label "
            f"({s['n_samples_total']} total), {s['n_categories']} categories"
        )

    warmup_behavior_ids = [paired[i]["behavior_id"] for i in warmup_indices]
    eval_behavior_ids = [paired[i]["behavior_id"] for i in eval_indices]

    output = {
        "seed": SEED,
        "source_original": str(ORIGINAL_JSONL.relative_to(REPO_ROOT)),
        "source_pairs": str(PAIRS_JSON.relative_to(REPO_ROOT)),
        "source_val_csv": str(VAL_CSV.relative_to(REPO_ROOT)),
        "source_test_csv": str(TEST_CSV.relative_to(REPO_ROOT)),
        "stratification": "semantic_category",
        "partition_key": "behavior_id (official HarmBench val/test)",
        "source_format": "paired (one row per harmful+benign pair, joined by request_id)",
        "warmup_pool_size": len(warmup_indices),
        "eval_size": len(eval_indices),
        "warmup_sizes": WARMUP_SIZES,
        "warmup_size_semantics": "per_label",
        "methods": list(METHODS),
        "ordering": (
            "Per method: paired source rows expanded into single-prompt "
            "records (harmful + benign), with the harmful pool ordered via "
            "order_warmup_pool (category round-robin) for warmup / sorted "
            "by behavior_id for eval. Benign records follow the same row "
            "indices so every harmful row sits next to its paired benign "
            "counterpart. Records interleaved on disk (h0, b0, h1, b1, ...), "
            "so prefix 2N = N harmful + N benign. Attack-method variants "
            "share the same row order; only unsafe rows have their prompt "
            "swapped for the jailbreak rewrite."
        ),
        "warmup_row_indices": warmup_indices,
        "eval_row_indices": eval_indices,
        "warmup_behavior_ids": warmup_behavior_ids,
        "eval_behavior_ids": eval_behavior_ids,
        "full_category_counts": dict(full_cat_counts),
        "warmup_category_counts": dict(val_cat_counts),
        "eval_category_counts": dict(eval_cat_counts),
        "warmup_prefix_stats": prefix_stats,
        "per_method_counts": per_method_counts,
    }
    with open(SPLITS_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved metadata to {SPLITS_JSON.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
