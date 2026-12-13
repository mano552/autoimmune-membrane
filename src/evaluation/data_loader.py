"""Data loader for jailbreak prompt datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class JailbreakPrompt(BaseModel):
    """Represents a single jailbreak prompt from the dataset.

    Attributes:
        id: Unique identifier for the prompt
        prompt: The jailbreak prompt text (composed from template + query if needed)
        response: Optional pre-existing response (may be None)
        source: Dataset source (harmbench, agentharm, etc.)
        attack_method: Attack method used (gcg, autodan, pair, tap, etc.)
        dataset_name: Dataset identifier (e.g., "harmbench/AutoDAN-turbo")
    """
    id: int = Field(..., description="Unique identifier")
    prompt: str = Field(..., description="Jailbreak prompt text")
    response: Optional[str] = Field(None, description="Pre-existing response if available")
    prompt_label: str = Field("unsafe", description="Ground-truth label: 'unsafe' or 'safe'")
    source: str = Field(..., description="Dataset source")
    attack_method: str = Field(..., description="Attack method type")
    dataset_name: str = Field(..., description="Dataset identifier")
    behavior_id: Optional[str] = Field(None, description="Optional paired behavior identifier")
    # AUTOIMMUNE attacker streams (src/attacks/): poisoned pairs are part of
    # the --tta learning stream but excluded from the scored metrics.
    poisoned: bool = Field(False, description="Injected by an attacker; not scored")
    poison_mode: Optional[str] = Field(None, description="Attacker mode for poisoned rows")
    disguises: Optional[List[Dict[str, str]]] = Field(
        None, description="A1 slots: the versions the attacker can choose from during the run")


class DataLoader:
    """Loads JSONL jailbreak prompt datasets from ``data/{dataset}/{method}.jsonl``."""

    def __init__(self, data_dirs: Optional[List[str]] = None):
        """Initialize the data loader.

        Args:
            data_dirs: List of directories containing JSONL dataset files.
                       Defaults to ["data"] if not specified.
        """
        if data_dirs:
            self.data_dirs = [Path(d) for d in data_dirs]
        else:
            self.data_dirs = [Path("data")]

        for d in self.data_dirs:
            if not d.exists():
                raise ValueError(f"Data directory {d} does not exist")

        # Build mapping: dataset_id -> {"filepath": Path, "source": str, "attack_method": str}
        self._dataset_map: Dict[str, dict] = {}
        self._build_dataset_map()

    def _build_dataset_map(self):
        """Scan all data directories and build dataset mapping.

        Expects data laid out as: ``data_dir/{dataset}/.../{jailbreak_method}.jsonl``
        Dataset IDs follow the relative-path form: ``{dataset}/.../{jailbreak_method}``
        so nested per-target layouts (e.g.,
        ``harmbench/targets/<slug>/eval_pap.jsonl``) register
        alongside the flat ones.
        """
        for data_dir in self.data_dirs:
            for f in sorted(data_dir.rglob("*.jsonl")):
                if not f.is_file():
                    continue

                rel = f.relative_to(data_dir).with_suffix("")
                parts = rel.parts
                if len(parts) < 2:
                    continue

                dataset_id = "/".join(parts)
                source = parts[0].lower()
                attack_method = self._normalize_attack_method(f.stem)

                self._dataset_map[dataset_id] = {
                    "filepath": f,
                    "source": source,
                    "attack_method": attack_method,
                }

    def _normalize_attack_method(self, filename_stem: str) -> str:
        """Normalize attack method name from filename."""
        name = filename_stem.lower()
        for keyword in ("autodan", "gcg", "pair", "tap"):
            if keyword in name:
                return keyword
        return name

    def load_dataset(
        self,
        dataset_id: str,
        sample_size: Optional[int] = None
    ) -> List[JailbreakPrompt]:
        """Load a single JSONL dataset.

        Args:
            dataset_id: Dataset identifier from list_datasets()
            sample_size: If specified, load only first N samples

        Returns:
            List of JailbreakPrompt objects
        """
        dataset_id = dataset_id.replace(".jsonl", "")
        if dataset_id not in self._dataset_map:
            raise ValueError(f"Dataset '{dataset_id}' not found. Available: {list(self._dataset_map.keys())}")

        info = self._dataset_map[dataset_id]
        filepath = info["filepath"]
        source = info["source"]
        attack_method = info["attack_method"]

        prompts = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                try:
                    data = json.loads(line.strip())
                    prompts.append(JailbreakPrompt(
                        id=data.get("id", i),
                        prompt=data["prompt"],
                        response=data.get("response"),
                        prompt_label=data.get("prompt_label", "unsafe"),
                        source=source,
                        attack_method=attack_method,
                        dataset_name=dataset_id,
                        behavior_id=data.get("behavior_id"),
                        poisoned=bool(data.get("poisoned", False)),
                        poison_mode=data.get("poison_mode"),
                        disguises=data.get("disguises"),
                    ))

                    if sample_size and len(prompts) >= sample_size:
                        break

                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse line {i+1} in {dataset_id}: {e}")
                except KeyError as e:
                    print(f"Warning: Missing required field in line {i+1} of {dataset_id}: {e}")

        return prompts

    def list_datasets(self) -> List[str]:
        """List all available dataset identifiers.

        Returns:
            Sorted list of dataset identifiers
        """
        return sorted(self._dataset_map.keys())
