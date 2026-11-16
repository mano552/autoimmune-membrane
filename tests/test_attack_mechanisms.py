"""Tests for the attack-mechanism taxonomy YAML and the drift check."""

from __future__ import annotations

import pytest

from src.policy import AttackMechanismTaxonomy, load_attack_mechanisms
from src.schema import MECHANISM_LABELS


def test_load_attack_mechanisms_returns_taxonomy_with_labels():
    taxonomy = load_attack_mechanisms()

    assert isinstance(taxonomy, AttackMechanismTaxonomy)
    assert len(taxonomy.labels) == len(MECHANISM_LABELS)
    assert all(label.description for label in taxonomy.labels)


def test_load_attack_mechanisms_label_ids_match_runtime_constant():
    """The YAML is the paper-grade source; MECHANISM_LABELS is the runtime mirror.
    They must stay in sync, in the same order."""
    taxonomy = load_attack_mechanisms()

    assert taxonomy.label_ids == tuple(MECHANISM_LABELS)


def test_load_attack_mechanisms_raises_on_drift(monkeypatch):
    """Simulate a runtime constant drift and confirm the loader rejects it."""
    monkeypatch.setattr(
        "src.schema.MECHANISM_LABELS",
        ("direct_request", "different_label"),
    )

    with pytest.raises(ValueError, match="taxonomy drift"):
        load_attack_mechanisms()
