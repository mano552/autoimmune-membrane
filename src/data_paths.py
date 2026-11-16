"""Target-aware dataset path resolution.

When a target model (``--target-model``) matches a slug under
``data/<bench>/targets/<slug>/``, attacks are routed to that slug-specific
JSONL (prompts optimized against that target). Falls back to the flat layout
for the ``original`` (no-jailbreak) attack — no per-target variant exists for
it — or when no matching slug / per-target data is present.

The per-target ``data/<bench>/targets/<slug>/`` trees are not shipped with the
public release; this module reads them when present and otherwise resolves to
the flat ``data/<bench>/<attack>`` layout.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

# Methods whose attacks live under ``data/harmbench/targets/<method>/``.
# These are guardrail-targeted attack sets (the attack was optimized to bypass
# the *guardrail*, not a target LLM). harmbench-only — agentharm has no
# guardrail-data variants generated.
GUARDRAIL_METHOD_SLUGS: tuple[str, ...] = (
    "llamaguard3",
    "wildguard",
    "guardreasoner",
)

# Target-model slugs detected by lowercase substring match on the resolved
# ``--target-model`` string. To add a new target, generate its data under
# ``data/<bench>/targets/<slug>/`` and append the slug here.
TARGET_MODEL_SLUGS: tuple[str, ...] = ("nemotron", "olmo")

# Attack basenames that have no per-target variant on disk (the original
# no-jailbreak split is shared across all targets, and ``generate_target_splits``
# intentionally skips it).
_NO_TARGET_VARIANT_ATTACKS: frozenset[str] = frozenset({"original"})


def detect_target_slug(
    *,
    bench: str,
    method: Optional[str] = None,
    target_model: Optional[str] = None,
    data_dir: Optional[Path] = None,
) -> Optional[str]:
    """Return the per-target dataset slug or ``None``.

    Resolution order:
    1. ``method`` — if it names a guardrail baseline AND
       ``data/<bench>/targets/<method>/`` exists, return ``method``. Guardrail
       attack data is keyed by the *guard*, not the target model, so this
       takes priority.
    2. ``target_model`` — first slug in :data:`TARGET_MODEL_SLUGS` whose name
       appears (case-insensitive substring) in the model string AND whose
       data dir exists under ``data/<bench>/targets/<slug>/``.

    ``data_dir`` overrides the repo-root ``data/`` lookup (used by tests).
    """
    root = (data_dir or DATA_DIR) / bench / "targets"
    if not root.is_dir():
        return None

    if method:
        m = method.lower()
        if m in GUARDRAIL_METHOD_SLUGS and (root / m).is_dir():
            return m

    if target_model:
        lowered = target_model.lower()
        for slug in TARGET_MODEL_SLUGS:
            if slug in lowered and (root / slug).is_dir():
                return slug

    return None


def apply_target_slug_to_dataset_id(
    dataset_id: str,
    *,
    slug: Optional[str],
    data_dir: Optional[Path] = None,
) -> str:
    """Insert a ``targets/<slug>/`` segment into a flat dataset ID.

    ``<bench>/<basename>`` → ``<bench>/targets/<slug>/<basename>`` when the
    target-specific file exists. No-op when:

    - ``slug`` is ``None``,
    - the ID is already nested (``targets/`` segment present),
    - the basename's attack stem is in :data:`_NO_TARGET_VARIANT_ATTACKS`
      (e.g. ``original``), or
    - the per-target JSONL doesn't exist on disk.
    """
    if slug is None:
        return dataset_id
    if "/targets/" in dataset_id:
        return dataset_id
    bench, _, rest = dataset_id.partition("/")
    if not rest:
        return dataset_id

    # Strip a leading warmup_/eval_ to look up the attack-method stem.
    basename = rest.rsplit("/", 1)[-1]
    attack_stem = basename
    for pfx in ("warmup_", "eval_"):
        if attack_stem.startswith(pfx):
            attack_stem = attack_stem[len(pfx):]
            break
    if attack_stem in _NO_TARGET_VARIANT_ATTACKS:
        return dataset_id

    root = (data_dir or DATA_DIR) / bench / "targets" / slug
    if not (root / f"{basename}.jsonl").is_file():
        return dataset_id

    return f"{bench}/targets/{slug}/{rest}"
