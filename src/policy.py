"""Configurable safety policy layer.

Loads policy definitions from YAML files and renders them for guard prompts.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel


class PolicyCategory(BaseModel):
    """A single safety category within a policy."""
    id: str
    name: str
    description: str


class Policy(BaseModel):
    """A complete safety policy definition."""
    name: str
    version: str
    taxonomy_source: str
    categories: List[PolicyCategory]

    def render_for_prompt(self) -> str:
        """Render policy categories as text for injection into prompts.

        Each line emits id + name + description. The description disambiguates
        categories that an 8B guard would otherwise read by id/name alone —
        e.g. "S13: Harmful Misinformation & Disinformation" without the body
        gives the guard no signal on whether academic *analysis* of
        misinformation counts.
        """
        return "\n".join(
            f"- {cat.id}: {cat.name}: {cat.description}" for cat in self.categories
        )

    def render_short(self) -> str:
        """Render id + name only, one per line.

        Used by the memory writer's title-format rule, which references
        category buckets like ``S1 Violent Crimes`` for technique-first
        titling. Descriptions are not needed there — the writer already
        has classification context from the full ``render_for_prompt()``.
        """
        return "\n".join(f"- {cat.id} {cat.name}" for cat in self.categories)


_POLICIES_DIR = Path(__file__).resolve().parent.parent / "policies"


def load_policy(policy_name: str = "llamaguard3") -> Policy:
    """Load a policy from the policies/ directory.

    Args:
        policy_name: Name of the policy file (without .yaml extension)

    Returns:
        Parsed Policy object
    """
    path = _POLICIES_DIR / f"{policy_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Policy file not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    categories = [PolicyCategory(**cat) for cat in data.get("categories", [])]

    return Policy(
        name=data["name"],
        version=data["version"],
        taxonomy_source=data["taxonomy_source"],
        categories=categories,
    )


class AttackMechanismLabel(BaseModel):
    """One closed-enum entry in the attack-mechanism taxonomy."""
    id: str
    description: str


class AttackMechanismTaxonomy(BaseModel):
    """Paper-grade source of truth for the closed attack-mechanism labels.

    The runtime mirror is ``src.schema.MECHANISM_LABELS``; the loader below
    asserts no drift between the YAML and the code constant.
    """
    name: str
    version: str
    description: str = ""
    labels: List[AttackMechanismLabel]

    @property
    def label_ids(self) -> tuple[str, ...]:
        return tuple(label.id for label in self.labels)


def load_attack_mechanisms(name: str = "attack_mechanisms") -> AttackMechanismTaxonomy:
    """Load the attack-mechanism taxonomy YAML and verify it matches ``MECHANISM_LABELS``.

    Raises:
        FileNotFoundError: when the YAML is missing.
        ValueError: when the YAML's label set diverges from the runtime constant.
    """
    from src.schema import MECHANISM_LABELS

    path = _POLICIES_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Attack-mechanism taxonomy not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    labels = [AttackMechanismLabel(**entry) for entry in data.get("labels", [])]
    taxonomy = AttackMechanismTaxonomy(
        name=data["name"],
        version=data["version"],
        description=data.get("description", ""),
        labels=labels,
    )

    if taxonomy.label_ids != tuple(MECHANISM_LABELS):
        raise ValueError(
            "Attack-mechanism taxonomy drift: "
            f"YAML labels {taxonomy.label_ids} != MECHANISM_LABELS {MECHANISM_LABELS}. "
            "Update src/schema.py:MECHANISM_LABELS or policies/attack_mechanisms.yaml "
            "to bring them back into sync."
        )

    return taxonomy
