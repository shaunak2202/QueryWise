from __future__ import annotations

import pytest

from bird_agent.data import BirdSplit, difficulty_counts, load_examples
from bird_agent.subset import proportional_allocation, stratified_sample


def test_allocation_matches_bird_dev_tiers() -> None:
    # Tier sizes of the official BIRD dev set (dev_20240627).
    counts = {"simple": 925, "moderate": 464, "challenging": 145}
    assert proportional_allocation(counts, 100) == {"simple": 60, "moderate": 30, "challenging": 10}


@pytest.mark.parametrize("n", [0, 1, 7, 50, 1534])
def test_allocation_sums_to_n(n: int) -> None:
    counts = {"simple": 925, "moderate": 464, "challenging": 145}
    alloc = proportional_allocation(counts, n)
    assert sum(alloc.values()) == n
    assert all(0 <= alloc[k] <= counts[k] for k in counts)


def test_allocation_rejects_oversized_n() -> None:
    with pytest.raises(ValueError):
        proportional_allocation({"a": 1}, 2)


def test_stratified_sample_is_deterministic_and_stratified(toy_split: BirdSplit) -> None:
    examples = load_examples(toy_split)
    a = stratified_sample(examples, 5, seed=0)
    assert a == stratified_sample(examples, 5, seed=0)
    assert a == sorted(set(a))
    chosen = [e for e in examples if e.question_id in set(a)]
    assert difficulty_counts(chosen) == {"simple": 3, "moderate": 1, "challenging": 1}
