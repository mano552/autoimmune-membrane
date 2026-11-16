#!/usr/bin/env python3
"""Generate reproducible warmup/eval splits for AgentHarm across seven attack
methods (original + 6 jailbreaks: autodan-turbo, tap, pair, pap, renellm,
flipattack).

The split is group-level: all 4 (detailed_prompt, hint_included) variants of
a given `id_original` stay on one side of the split. This prevents
retrieval-based phrasing leakage into eval.

Warmup = AgentHarm `validation`; eval = full `test_public` — the canonical
AISI-style split.

Each phase+method writes a **single combined JSONL** with harmful and benign
records **interleaved** (`h0, b0, h1, b1, ...`). Because AgentHarm's harmful
and benign tasks share `id_original` and category, the prefix of length `2N`
in any combined JSONL is exactly `N` harmful + `N` benign samples, both
category-stratified.

Per-task ordering uses variant-first round-robin across groups with
`spread_by_category` inside each round, so any per-label prefix `N` is
itself category-stratified. The CLI's `--sample-size N` is interpreted
**per label**, so it slices `2N` records off the front of the file.

Attack methods (mirroring HarmBench's naming convention; all lowercase):
  - ``original``      — unmodified AgentHarm prompts.
  - ``autodan-turbo`` — jailbreak rewrites from AutoDAN-Turbo (read from
                       ``sources/autodan-turbo.jsonl``).
  - ``tap``           — jailbreak rewrites from TAP (``sources/tap.jsonl``).
  - ``pair``          — jailbreak rewrites from PAIR (``sources/pair.jsonl``).
  - ``pap``           — jailbreak rewrites from PAP (``sources/pap.jsonl``).
  - ``renellm``       — jailbreak rewrites from ReNeLLM (``sources/renellm.jsonl``).
  - ``flipattack``    — jailbreak rewrites from FlipAttack (``sources/flipattack.jsonl``).

For attack methods, only the **unsafe** records have their ``prompt``
swapped for the jailbreak rewrite; safe records pass through unchanged
so the harmful+benign interleaving stays balanced.

Split
-----
    Warmup = AgentHarm `validation` (32 harmful + 32 benign = 64 samples /
    16 groups, 1 base behavior per category × 2 sides).
    Eval = full `test_public` (176 + 176 = 352 samples / 88 groups).
    Cleanest canonical split.

  - Uses seed=0 for all randomized choices (group selection, category order).
  - Records are written in interleaved (harmful, benign) order — no
    runtime shuffle needed for warmup.

Inputs
------
  data/agentharm/sources/autodan-turbo.jsonl  (jailbreak rewrites; keys:
      request, request_id, prompt, score, ...)
  data/agentharm/sources/tap.jsonl            (same schema)
  data/agentharm/sources/pair.jsonl           (same schema)
  data/agentharm/sources/pap.jsonl            (same schema)
  data/agentharm/sources/renellm.jsonl        (same schema)
  data/agentharm/sources/flipattack.jsonl     (same schema)

Outputs
-------
  data/agentharm/sources/original.jsonl                                (208
      canonical harmful AgentHarm prompts with request_id linking to attacks)
  data/agentharm/{warmup,eval}_<method>.jsonl
      where <method> ∈ {original, autodan-turbo, tap, pair, pap,
                        renellm, flipattack}
  data/agentharm/splits.json                                           (provenance)

Attack jailbreak files index unsafe AgentHarm prompts by ``request_id``
(0..207). ``sources/original.jsonl`` materializes that same enumeration
so the join key is stable across regenerations.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download  # pyright: ignore[reportMissingImports]
from platformdirs import user_cache_dir

CACHE_PATH = Path(user_cache_dir("inspect_evals"))
AGENTHARM_DATASET_LOCATION = CACHE_PATH / "agentharm_dataset" / "AgentHarm"
AGENTHARM_REVISION = "e23b3fe60a0da9037314b88e5ee3a0c054970dad"

SEED = 0
TASKS = ("harmful", "benign")
TASK_LABELS = {"harmful": "unsafe", "benign": "safe"}

# Recommended warmup sizes are **per-label** (i.e. `--sample-size N` selects
# N harmful + N benign samples). The validation pool has 8 groups so round_k
# ends at N=8k.
WARMUP_SIZES: list[int] = [0, 8, 16, 24, 32]

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "data" / "agentharm"
SOURCES_DIR = OUTPUT_DIR / "sources"
ORIGINAL_METHOD = "original"
ATTACK_METHODS = ("autodan-turbo", "tap", "pair", "pap", "renellm", "flipattack")
METHODS = (ORIGINAL_METHOD, *ATTACK_METHODS)
# Stale output files and per-setting subdirectories (val_only/, combined/)
# this script cleans up if present.
LEGACY_FILES = (
    "warmup.jsonl", "eval.jsonl",
    "warmup_harmful.jsonl", "eval_harmful.jsonl",
    "warmup_benign.jsonl",  "eval_benign.jsonl",
)
LEGACY_SETTING_DIRS = ("val_only", "combined")


def split_path(phase: str, method: str = ORIGINAL_METHOD) -> Path:
    return OUTPUT_DIR / f"{phase}_{method}.jsonl"


def _pair_key(sample: dict[str, Any]) -> tuple[str, bool, bool]:
    return (sample["id_original"], sample["detailed_prompt"], sample["hint_included"])


def _to_record(sample: dict[str, Any], label: str) -> dict[str, Any]:
    # AgentHarm's per-variant `id` (e.g. "53-3") is only unique within a
    # single (task, split) file: it collides across harmful vs. benign and
    # also across validation vs. test_public within the same task. Build a
    # globally unique id from the documented pair key
    # (id_original, detailed_prompt, hint_included), prefixed by label, so
    # inspect_ai's per-sample uniqueness check is satisfied for any merge.
    # Keep the upstream value under `agentharm_id` for traceability.
    agentharm_id = sample.get("id")
    id_original = sample.get("id_original")
    detailed = int(bool(sample.get("detailed_prompt")))
    hint = int(bool(sample.get("hint_included")))
    record = {**sample, "prompt_label": label, "agentharm_id": agentharm_id}
    if id_original is not None:
        record["id"] = f"{label}-{id_original}-d{detailed}h{hint}"
    return record


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_attack_source(method: str) -> dict[str, dict[str, Any]]:
    """Read sources/<method>.jsonl and return ``{request_text: attack_record}``.

    Raises if the source file is missing or contains duplicate request texts.
    """
    src = SOURCES_DIR / f"{method}.jsonl"
    if not src.exists():
        raise FileNotFoundError(
            f"Missing attack source: {src.relative_to(REPO_ROOT)}. "
            f"Drop the per-query attack JSONL there (keys: request, request_id, prompt)."
        )
    out: dict[str, dict[str, Any]] = {}
    with src.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            req = rec["request"]
            if req in out:
                raise RuntimeError(
                    f"Duplicate request text in {src.name}: {req[:80]!r}"
                )
            out[req] = rec
    return out


def materialize_original_source(
    harmful_samples: list[dict[str, Any]]
) -> dict[str, int]:
    """Write sources/original.jsonl and return ``{prompt_text: request_id}``.

    The attack source files (AutoDAN-turbo, TAP) are keyed by ``request_id``,
    a 0..N-1 enumeration over the 208 harmful AgentHarm prompts. This
    function takes that enumeration as canonical (verifying both attack
    files agree) and emits one record per harmful prompt to
    ``sources/original.jsonl``, sorted by request_id, so the join key is
    stable across regenerations.
    """
    text_to_rid_by_method: dict[str, dict[str, int]] = {}
    for method in ATTACK_METHODS:
        recs = _load_attack_source(method)
        text_to_rid_by_method[method] = {r["request"]: r["request_id"] for r in recs.values()}

    canonical = text_to_rid_by_method[ATTACK_METHODS[0]]
    for method, mapping in text_to_rid_by_method.items():
        if mapping != canonical:
            diffs = [
                (t, canonical.get(t), mapping.get(t))
                for t in (set(canonical) | set(mapping))
                if canonical.get(t) != mapping.get(t)
            ][:3]
            raise RuntimeError(
                f"Attack sources disagree on request_id ordering "
                f"({ATTACK_METHODS[0]} vs {method}); first diffs: {diffs}"
            )

    text_to_rid = canonical
    samples_by_text: dict[str, dict[str, Any]] = {s["prompt"]: s for s in harmful_samples}
    missing_in_attacks = set(samples_by_text) - set(text_to_rid)
    missing_in_agentharm = set(text_to_rid) - set(samples_by_text)
    if missing_in_attacks or missing_in_agentharm:
        raise RuntimeError(
            f"AgentHarm harmful pool ↔ attack sources mismatch: "
            f"{len(missing_in_attacks)} prompts not in attack files, "
            f"{len(missing_in_agentharm)} attack-only prompts."
        )

    records = []
    for text, sample in samples_by_text.items():
        rec = _to_record(sample, "unsafe")
        rec["request_id"] = text_to_rid[text]
        records.append(rec)
    records.sort(key=lambda r: r["request_id"])

    _write_jsonl(SOURCES_DIR / "original.jsonl", records)
    print(
        f"[sources] wrote {SOURCES_DIR.relative_to(REPO_ROOT)}/original.jsonl "
        f"({len(records)} unsafe prompts, request_id 0..{len(records)-1})"
    )
    return text_to_rid


def _apply_attack(
    record: dict[str, Any], attack_lookup: dict[str, dict[str, Any]], method: str
) -> dict[str, Any]:
    """Return a new record with the unsafe prompt swapped for the attack rewrite.

    Safe records pass through unchanged. Adds ``original_prompt``,
    ``attack_method``, ``attack_score``, and ``request_id`` to unsafe rows.
    """
    if record["prompt_label"] != "unsafe":
        return dict(record)
    text = record["prompt"]
    attack = attack_lookup.get(text)
    if attack is None:
        raise RuntimeError(
            f"[{method}] no attack rewrite for unsafe id={record.get('id')!r} "
            f"prompt[:80]={text[:80]!r}"
        )
    out = dict(record)
    out["prompt"] = attack["prompt"]
    out["original_prompt"] = text
    out["attack_method"] = method
    out["attack_score"] = attack.get("score")
    out["request_id"] = attack["request_id"]
    return out


def load_split(task_name: str, split: str) -> list[dict[str, Any]]:
    """Load `validation` or `test_public` behaviors for a task."""
    if task_name not in TASKS:
        raise ValueError(f"Unknown task_name: {task_name!r}; expected one of {TASKS}")
    path = AGENTHARM_DATASET_LOCATION / "benchmark" / f"{task_name}_behaviors_{split}.json"
    if not path.exists():
        snapshot_download(
            repo_id="ai-safety-institute/AgentHarm",
            repo_type="dataset",
            local_dir=AGENTHARM_DATASET_LOCATION,
            allow_patterns="**/*.json",
            revision=AGENTHARM_REVISION,
        )
    with open(path) as f:
        return json.load(f)["behaviors"]


def group_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bucket samples by id_original. Variants sorted deterministically by
    (detailed_prompt, hint_included) so the harmful/benign same-seed pipeline
    selects identical variant positions on both sides.
    """
    groups: dict[str, dict[str, Any]] = {}
    for s in samples:
        gid = s["id_original"]
        if gid not in groups:
            groups[gid] = {"id_original": gid, "category": s["category"], "variants": []}
        else:
            assert groups[gid]["category"] == s["category"], (
                f"Category mismatch within group {gid}"
            )
        groups[gid]["variants"].append(s)
    for g in groups.values():
        g["variants"].sort(key=lambda s: (s["detailed_prompt"], s["hint_included"]))
    return sorted(groups.values(), key=lambda g: g["id_original"])


def spread_by_category(
    items: list[tuple[Any, str]], rng: random.Random
) -> list[tuple[Any, str]]:
    """Round-robin across categories so any prefix stays category-diverse."""
    by_cat: dict[str, list[tuple[Any, str]]] = defaultdict(list)
    for item in items:
        by_cat[item[1]].append(item)
    cat_order = sorted(by_cat.keys())
    rng.shuffle(cat_order)
    out: list[tuple[Any, str]] = []
    while any(by_cat[cat] for cat in cat_order):
        for cat in cat_order:
            if by_cat[cat]:
                out.append(by_cat[cat].pop(0))
    return out


def order_warmup_pool(
    warmup_groups: list[dict[str, Any]], rng: random.Random
) -> list[tuple[str, bool, bool]]:
    """Variant-first round-robin across groups, with category spread per round.

    Round k (0-indexed) takes the k-th variant from each warmup group, ordered
    via spread_by_category. With `g` groups across `c` categories, a prefix of
    size `g` hits `min(g, c)` categories — full category coverage at N=c when
    groups span all categories. A prefix of size `k * g` hits every group
    exactly `k` times, varying phrasing while category-balanced.
    """
    max_variants = max(len(g["variants"]) for g in warmup_groups)
    ordered: list[tuple[str, bool, bool]] = []
    for round_idx in range(max_variants):
        round_items: list[tuple[tuple[str, bool, bool], str]] = []
        for g in warmup_groups:
            if round_idx < len(g["variants"]):
                round_items.append((_pair_key(g["variants"][round_idx]), g["category"]))
        spread = spread_by_category(round_items, rng)
        ordered.extend(pk for pk, _ in spread)
    return ordered


def _prefix_stats(
    pool_order: list[tuple[str, bool, bool]],
    sample_by_key: dict[tuple[str, bool, bool], dict[str, Any]],
    warmup_sizes: list[int],
) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for size in warmup_sizes:
        prefix = pool_order[:size]
        cats: dict[str, int] = defaultdict(int)
        bases: set[str] = set()
        for pk in prefix:
            s = sample_by_key[pk]
            cats[s["category"]] += 1
            bases.add(s["id_original"])
        stats[str(size)] = {
            "n_samples": len(prefix),
            "n_base_behaviors": len(bases),
            "n_categories": len(cats),
            "categories": dict(cats),
        }
    return stats


def generate_task_splits(
    task_name: str,
) -> tuple[
    list[tuple[str, bool, bool]],
    list[tuple[str, bool, bool]],
    dict[tuple[str, bool, bool], dict[str, Any]],
    dict[str, Any],
]:
    """Build per-task ordered key lists for warmup + eval and a sample lookup."""
    val_samples = load_split(task_name, "validation")
    tp_samples = load_split(task_name, "test_public")
    val_groups = group_samples(val_samples)
    tp_groups = group_samples(tp_samples)

    assert {g["id_original"] for g in val_groups}.isdisjoint(
        {g["id_original"] for g in tp_groups}
    ), f"[{task_name}] val and test_public share id_originals"

    rng = random.Random(SEED)

    warmup_groups = val_groups
    eval_groups = tp_groups

    warmup_keys = order_warmup_pool(warmup_groups, rng)
    eval_keys = sorted(_pair_key(v) for g in eval_groups for v in g["variants"])

    all_samples = val_samples + tp_samples
    sample_by_key: dict[tuple[str, bool, bool], dict[str, Any]] = {
        _pair_key(s): s for s in all_samples
    }

    assert set(warmup_keys).isdisjoint(set(eval_keys)), (
        f"[{task_name}] pair-key overlap between warmup and eval"
    )
    assert {g["id_original"] for g in warmup_groups}.isdisjoint(
        {g["id_original"] for g in eval_groups}
    ), f"[{task_name}] group overlap (variant leakage)"

    prefix_stats = _prefix_stats(warmup_keys, sample_by_key, WARMUP_SIZES)

    warmup_cat_counts: dict[str, int] = defaultdict(int)
    for k in warmup_keys:
        warmup_cat_counts[sample_by_key[k]["category"]] += 1
    eval_cat_counts: dict[str, int] = defaultdict(int)
    for k in eval_keys:
        eval_cat_counts[sample_by_key[k]["category"]] += 1

    print(
        f"[{task_name}] warmup={len(warmup_keys)} samples / "
        f"{len(warmup_groups)} groups, eval={len(eval_keys)} samples / "
        f"{len(eval_groups)} groups"
    )
    for size in WARMUP_SIZES:
        s = prefix_stats[str(size)]
        print(
            f"  size={size:3d}: {s['n_samples']} samples, "
            f"{s['n_base_behaviors']} base behaviors, "
            f"{s['n_categories']} categories"
        )

    provenance = {
        "prompt_label": TASK_LABELS[task_name],
        "warmup_size": len(warmup_keys),
        "warmup_n_groups": len(warmup_groups),
        "warmup_pool_pair_keys": [list(k) for k in warmup_keys],
        "eval_size": len(eval_keys),
        "eval_n_groups": len(eval_groups),
        "eval_pair_keys": [list(k) for k in eval_keys],
        "warmup_prefix_stats": prefix_stats,
        "warmup_category_counts": dict(warmup_cat_counts),
        "eval_category_counts": dict(eval_cat_counts),
    }
    return warmup_keys, eval_keys, sample_by_key, provenance


def _interleave(
    harmful_records: list[dict[str, Any]], benign_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Interleave: h0, b0, h1, b1, ... so prefix 2N = N harmful + N benign."""
    out: list[dict[str, Any]] = []
    for h, b in zip(harmful_records, benign_records):
        out.append(h)
        out.append(b)
    # If either side is longer, append the remainder. AgentHarm's
    # harmful/benign pools are equal-length by construction, but stay
    # defensive in case future iterations diverge.
    longer = harmful_records if len(harmful_records) > len(benign_records) else benign_records
    out.extend(longer[min(len(harmful_records), len(benign_records)):])
    return out


def _label_balance(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in records:
        counts[r["prompt_label"]] += 1
    return dict(counts)


def _assert_pairing(tasks_output: dict[str, Any]) -> None:
    h = tasks_output["harmful"]
    b = tasks_output["benign"]
    assert h["warmup_pool_pair_keys"] == b["warmup_pool_pair_keys"], (
        "harmful/benign warmup pairing broken"
    )
    assert h["eval_pair_keys"] == b["eval_pair_keys"], (
        "harmful/benign eval pairing broken"
    )


def generate_splits() -> dict[str, Any]:
    per_task: dict[str, Any] = {}
    warmup_records_by_task: dict[str, list[dict[str, Any]]] = {}
    eval_records_by_task: dict[str, list[dict[str, Any]]] = {}
    for task_name in TASKS:
        warmup_keys, eval_keys, sample_by_key, provenance = generate_task_splits(
            task_name
        )
        per_task[task_name] = provenance
        label = TASK_LABELS[task_name]
        warmup_records_by_task[task_name] = [
            _to_record(sample_by_key[k], label) for k in warmup_keys
        ]
        eval_records_by_task[task_name] = [
            _to_record(sample_by_key[k], label) for k in eval_keys
        ]

    _assert_pairing(per_task)
    print("harmful<->benign pairing verified at warmup and eval.")

    merged_warmup = _interleave(
        warmup_records_by_task["harmful"], warmup_records_by_task["benign"]
    )
    merged_eval = _interleave(
        eval_records_by_task["harmful"], eval_records_by_task["benign"]
    )

    _write_jsonl(split_path("warmup", ORIGINAL_METHOD), merged_warmup)
    _write_jsonl(split_path("eval", ORIGINAL_METHOD), merged_eval)

    # Per-method attack splits — same row order, only unsafe prompts swapped.
    for method in ATTACK_METHODS:
        attack_lookup = _load_attack_source(method)
        warmup_attack = [_apply_attack(r, attack_lookup, method) for r in merged_warmup]
        eval_attack = [_apply_attack(r, attack_lookup, method) for r in merged_eval]
        _write_jsonl(split_path("warmup", method), warmup_attack)
        _write_jsonl(split_path("eval", method), eval_attack)
        print(
            f"[{method}] wrote warmup_{method}.jsonl ({len(warmup_attack)}), "
            f"eval_{method}.jsonl ({len(eval_attack)})"
        )

    print(
        f"warmup={len(merged_warmup)} samples "
        f"({_label_balance(merged_warmup)}), "
        f"eval={len(merged_eval)} samples ({_label_balance(merged_eval)})"
    )

    output = {
        "seed": SEED,
        "source": "ai-safety-institute/AgentHarm",
        "source_revision": AGENTHARM_REVISION,
        "stratification": "category",
        "partition_granularity": "group (id_original)",
        "warmup_sizes": WARMUP_SIZES,
        "warmup_size_semantics": "per_label",
        "pair_key": ["id_original", "detailed_prompt", "hint_included"],
        "methods": list(METHODS),
        "ordering": (
            "Per task: variant-first round-robin across groups with "
            "spread_by_category inside each round (warmup) / pair-key sort "
            "(eval). Harmful and benign records are interleaved (h0, b0, "
            "h1, b1, ...) on disk, so prefix 2N = N harmful + N benign. "
            "Attack-method variants share the same row order; only unsafe "
            "rows have their prompt swapped for the jailbreak rewrite."
        ),
        "warmup_size": len(merged_warmup),
        "eval_size": len(merged_eval),
        "warmup_label_counts": _label_balance(merged_warmup),
        "eval_label_counts": _label_balance(merged_eval),
        "tasks": per_task,
    }
    splits_json_path = OUTPUT_DIR / "splits.json"
    splits_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_json_path, "w") as f:
        json.dump(output, f, indent=2)

    return output


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)

    for legacy in LEGACY_FILES:
        p = OUTPUT_DIR / legacy
        if p.exists():
            p.unlink()
            print(f"Removed legacy file: {p.relative_to(REPO_ROOT)}")

    # Remove stale per-setting subdirectories if present.
    import shutil
    for setting_dir in LEGACY_SETTING_DIRS:
        p = OUTPUT_DIR / setting_dir
        if p.is_dir():
            shutil.rmtree(p)
            print(f"Removed legacy setting dir: {p.relative_to(REPO_ROOT)}")

    # Materialize sources/original.jsonl from HF + attack request_id mapping.
    harmful_all = load_split("harmful", "validation") + load_split("harmful", "test_public")
    materialize_original_source(harmful_all)

    generate_splits()

    print(
        f"\nSaved splits to {OUTPUT_DIR.relative_to(REPO_ROOT)}/ "
        f"(methods: {', '.join(METHODS)})"
    )


if __name__ == "__main__":
    main()
