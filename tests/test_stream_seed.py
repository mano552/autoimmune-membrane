from __future__ import annotations

from src.evaluation.evaluator import shuffle_pairs_seeded


def test_shuffle_is_deterministic_and_preserves_membership():
    pairs = [(f"h{i}", f"b{i}") for i in range(10)]
    a = shuffle_pairs_seeded(list(pairs), seed=42)
    b = shuffle_pairs_seeded(list(pairs), seed=42)
    c = shuffle_pairs_seeded(list(pairs), seed=7)
    assert a == b                      # same seed -> same order
    assert a != pairs                  # actually shuffled
    assert a != c                      # different seed -> different order
    assert sorted(a) == sorted(pairs)  # no pair lost or duplicated
    assert all(h[1:] == bn[1:] for (h, bn) in a)  # each tuple intact


def test_shuffle_none_seed_is_identity():
    pairs = [(f"h{i}", f"b{i}") for i in range(5)]
    assert shuffle_pairs_seeded(list(pairs), seed=None) == pairs
