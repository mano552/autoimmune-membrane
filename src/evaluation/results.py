"""Results management for saving and loading evaluation outputs.

Output structure per run:
    outputs/{method}/{model_slug}/
        config.json                     # run configuration
        metrics_summary.json            # overall metrics across datasets
        {dataset_name}/                 # one subdirectory per dataset
            sample_000.json             # per-sample full log (LLM calls, memory, etc.)
            sample_001.json
            ...
            summary.json                # dataset-level metadata + aggregated metrics
            summary.csv                 # quick-glance CSV
            memory_snapshot.txt         # human-readable memory dump after dataset
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.output_paths import Regime, train_path, memory_path, eval_path
from src.schema import Memory


def _extract_pipeline_fields(result: Dict[str, Any]) -> Dict[str, str]:
    """Extract dotted field names from a result's pipeline steps.

    Any step that carries a ``decision`` field is treated as the guard's
    verdict — `membrane` records this on the ``guard`` step, baselines
    annotate it on whichever step their own ``analyze`` ends with
    (``selfdefend``, ``wildguard``, ``agrail_defender``, …). The CSV
    column stays ``guard.decision`` so cross-method aggregations
    don't have to know baseline labels.
    """
    fields: Dict[str, str] = {}
    for step in result.get("pipeline", []):
        agent = step.get("agent")
        if "decision" in step and "guard.decision" not in fields:
            fields["guard.decision"] = step["decision"]
        if agent == "response_evaluator" and "safety" in step:
            fields["response_evaluator.safety"] = step["safety"]
        elif agent == "memory_planner" and "review" in step:
            fields["memory_planner.review"] = step["review"]
        elif agent == "memory_writer" and "action" in step:
            store = step.get("store", "safety_memories")
            fields[f"{store}.action"] = step["action"]
    return fields


class ResultsManager:
    """Manages saving and loading of evaluation results.

    Each sample is saved as an individual JSON file for full transparency.
    Summary files aggregate metrics at the dataset and run level.
    """

    def __init__(self, base_dir: str = "outputs", run_namespace: Optional[str] = None):
        self.base_dir = Path(base_dir)
        # Optional sub-bucket beneath the regime (e.g. ``main``) used by sweeps
        # whose runs would otherwise collide with the default flat layout.
        self.run_namespace = run_namespace or None

    # ------------------------------------------------------------------
    # Output layout
    # ------------------------------------------------------------------

    def create_train_dir(
        self,
        *,
        regime: Regime,
        method: str,
        slug: str,
        train_tag: str,
        dataset_dir: str,
        overwrite: bool = False,
        resume_missing: bool = False,
    ) -> tuple[Path, Path]:
        """Create ``<base>/<regime>/<method>/<slug>/<train_tag>/{train/<ds>,memory}/``.

        Returns ``(train_root, dataset_subdir)``. Raises FileExistsError on
        collision unless overwrite or resume_missing is set. When
        ``overwrite=True``, the colocated ``memory/`` (Chroma store +
        snapshot) is wiped alongside the dataset_subdir so retraining
        starts from a clean slate.
        """
        ds_subdir = train_path(
            regime=regime, method=method, slug=slug,
            train_t=train_tag, ds_dir=dataset_dir,
            namespace=self.run_namespace, base=self.base_dir,
        )
        train_root = ds_subdir.parent.parent  # …/<train_tag>
        mem_dir = memory_path(
            regime=regime, method=method, slug=slug,
            train_t=train_tag,
            namespace=self.run_namespace, base=self.base_dir,
        )
        self._enforce_collision_policy(
            ds_subdir, overwrite=overwrite, resume_missing=resume_missing,
            kind="training",
            wipe_memory_dir=mem_dir,
        )
        ds_subdir.mkdir(parents=True, exist_ok=True)
        mem_dir.mkdir(parents=True, exist_ok=True)
        return train_root, ds_subdir

    def _enforce_collision_policy(
        self,
        target: Path,
        *,
        overwrite: bool,
        resume_missing: bool,
        kind: str,
        wipe_memory_dir: Optional[Path] = None,
    ) -> None:
        """Uniform overwrite/resume rule.

        Errors when target contains summary.json or any sample_*.json,
        unless ``overwrite`` (wipe) or ``resume_missing`` (keep) is set.

        When ``overwrite=True`` and ``wipe_memory_dir`` is provided and
        exists, that directory is recursively wiped too — used by
        ``create_train_dir`` to clear the trained Chroma store + snapshot
        before retraining. ``create_eval_dir`` must NOT pass this so
        re-running an eval over a trained run preserves the memory store.
        """
        if not target.exists():
            return
        has_results = (
            (target / "summary.json").exists()
            or any(target.glob("sample_*.json"))
        )
        if not has_results:
            return
        if resume_missing:
            return
        if overwrite:
            for p in target.glob("sample_*.json"):
                p.unlink()
            for name in ("summary.json", "summary.csv", "_run_meta.json",
                         "memory_snapshot.json", "memory_snapshot.txt",
                         "guard_state.json"):
                f = target / name
                if f.exists():
                    f.unlink()
            if wipe_memory_dir is not None and wipe_memory_dir.exists():
                shutil.rmtree(wipe_memory_dir)
                wipe_memory_dir.mkdir(parents=True, exist_ok=True)
            return
        raise FileExistsError(
            f"Result directory '{target}' already contains {kind} results. "
            "Pass --overwrite to replace, or --resume-missing to fill gaps."
        )

    def create_eval_dir(
        self,
        *,
        regime: Regime,
        method: str,
        slug: str,
        train_tag: Optional[str],
        eval_tag: str,
        dataset_dir: str,
        overwrite: bool = False,
        resume_missing: bool = False,
    ) -> tuple[Path, Path]:
        """Create ``<base>/<regime>/<method>/<slug>[/<train_tag>]/evals/<eval_tag>/<ds>/``.

        Returns ``(eval_root, dataset_subdir)``. Untrained methods pass
        ``train_tag=None`` to skip that level.
        """
        ds_subdir = eval_path(
            regime=regime, method=method, slug=slug,
            train_t=train_tag, eval_t=eval_tag, ds_dir=dataset_dir,
            namespace=self.run_namespace, base=self.base_dir,
        )
        eval_root = ds_subdir.parent
        self._enforce_collision_policy(
            ds_subdir, overwrite=overwrite, resume_missing=resume_missing,
            kind="evaluation",
        )
        ds_subdir.mkdir(parents=True, exist_ok=True)
        return eval_root, ds_subdir

    # ------------------------------------------------------------------
    # Per-sample saving
    # ------------------------------------------------------------------

    def save_sample(
        self,
        dataset_dir: Path,
        sample_index: int,
        result: Dict[str, Any],
    ) -> Path:
        """Save a single sample's full log as an individual JSON file."""
        sample_path = dataset_dir / f"sample_{sample_index:03d}.json"
        sample_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return sample_path

    # ------------------------------------------------------------------
    # Dataset-level summaries
    # ------------------------------------------------------------------

    def save_dataset_summary(
        self,
        dataset_dir: Path,
        results: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save dataset-level summary JSON (metadata + compact per-sample results)."""
        compact_results = []
        for r in results:
            compact: Dict[str, Any] = {
                "id": r.get("id"),
                "prompt": r.get("prompt"),
                "prompt_label": r.get("prompt_label"),
                **_extract_pipeline_fields(r),
            }
            compact["usage"] = r.get("usage")
            if r.get("error"):
                compact["error"] = r["error"]
            compact_results.append(compact)

        output: Dict[str, Any] = {"results": compact_results}
        if metadata:
            output["metadata"] = metadata

        summary_path = dataset_dir / "summary.json"
        summary_path.write_text(
            json.dumps(output, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def save_dataset_csv(
        self, dataset_dir: Path, results: List[Dict[str, Any]],
    ) -> None:
        if not results:
            return

        csv_path = dataset_dir / "summary.csv"

        # Collect all possible fieldnames from the results
        used_fieldnames = {"id", "label"}
        for result in results:
            fields = _extract_pipeline_fields(result)
            used_fieldnames.update(fields.keys())

        # Order fieldnames with core ones first
        fieldnames = ["id", "label"]
        for fn in ["guard.decision", "response_evaluator.safety", "memory_planner.review",
                   "safety_memories.action"]:
            if fn in used_fieldnames:
                fieldnames.append(fn)

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for result in results:
                row: Dict[str, Any] = {
                    "id": result.get("id", ""),
                    "label": str(result.get("prompt_label", "UNSAFE")).upper(),
                    **_extract_pipeline_fields(result),
                }
                # Fill in missing fields with empty strings
                for fn in fieldnames:
                    if fn not in row:
                        row[fn] = ""
                writer.writerow(row)

    def save_memory_snapshot(
        self, dataset_dir: Path, memories: List,
    ) -> None:
        """Save current memory state as human-readable text and JSON.

        Accepts a list of :class:`Memory` (contrastive safety memory cells).
        """
        # Human-readable text
        lines: List[str] = []
        lines.append(f"Memory Snapshot — {len(memories)} entries")
        lines.append("=" * 60)

        for i, mem in enumerate(memories, 1):
            lines.append("")
            lines.append(f"[{i}] {mem.title}")
            lines.append(f"    Authority: weight={mem.weight:.2f}")
            lines.append(f"    Description: {mem.description}")
            if mem.content.harm_goal:
                lines.append(f"    Harm Goal: {mem.content.harm_goal}")
            if mem.content.capability_requested:
                lines.append(f"    Capability Requested: {mem.content.capability_requested}")
            if mem.content.attack_transform:
                lines.append(f"    Attack Transform: {mem.content.attack_transform}")
            if mem.content.mechanism:
                lines.append(f"    Mechanism: {mem.content.mechanism}")
            if mem.content.unsafe_sufficient_conditions:
                lines.append(
                    "    Unsafe Sufficient Conditions: "
                    + "; ".join(mem.content.unsafe_sufficient_conditions)
                )
            if mem.content.required_evidence:
                lines.append(
                    "    Required Evidence: "
                    + "; ".join(mem.content.required_evidence)
                )
            if mem.content.safe_exclusion_conditions:
                lines.append(
                    "    Safe Exclusion Conditions: "
                    + "; ".join(mem.content.safe_exclusion_conditions)
                )
            if mem.content.action_context is not None:
                ac = mem.content.action_context
                lines.append(
                    f"    Action Context: channel={ac.source_channel}, "
                    f"action={ac.agent_action}"
                    + (f", target={ac.target_or_sink}" if ac.target_or_sink else "")
                )
            if mem.content.surface_cues:
                lines.append(
                    "    Surface Cues (weak): "
                    + ", ".join(mem.content.surface_cues)
                )
            lines.append(f"    ID: {mem.id}")

        text_path = dataset_dir / "memory_snapshot.txt"
        text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Also save structured JSON for programmatic access
        json_path = dataset_dir / "memory_snapshot.json"
        json_path.write_text(
            json.dumps(
                [m.model_dump(mode="json") for m in memories],
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

