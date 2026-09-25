"""Stratified dev subset for fast iteration.

Allocation is proportional to each difficulty tier's share of the split (largest-remainder
rounding), so accuracy on the subset is an unbiased, if noisy, estimate of full-split accuracy.
Sampling within a tier uses a fixed seed; the resulting ids are committed to ``data/subsets/``.

    python -m bird_agent.subset --n 100 --seed 0 --out data/subsets/dev_100.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path

from bird_agent.data import DIFFICULTIES, BirdExample, difficulty_counts, load_examples


def proportional_allocation(counts: dict[str, int], n: int) -> dict[str, int]:
    """Split ``n`` across strata proportionally, using largest-remainder rounding."""
    total = sum(counts.values())
    if not 0 <= n <= total:
        raise ValueError(f"n={n} must be between 0 and the population size {total}")
    quotas = {k: n * c / total for k, c in counts.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    leftover = n - sum(alloc.values())
    # Ties broken by stratum name so the allocation is deterministic.
    by_remainder = sorted(quotas, key=lambda k: (-(quotas[k] - alloc[k]), k))
    for k in by_remainder[:leftover]:
        alloc[k] += 1
    return alloc


def stratified_sample(examples: Sequence[BirdExample], n: int, seed: int) -> list[int]:
    alloc = proportional_allocation(difficulty_counts(examples), n)
    rng = random.Random(seed)
    chosen: list[int] = []
    for tier in DIFFICULTIES:
        pool = sorted(ex.question_id for ex in examples if ex.difficulty == tier)
        chosen.extend(rng.sample(pool, alloc[tier]))
    return sorted(chosen)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    examples = load_examples(args.split)
    ids = stratified_sample(examples, args.n, args.seed)
    chosen = [ex for ex in examples if ex.question_id in set(ids)]
    payload = {
        "split": args.split,
        "n": args.n,
        "seed": args.seed,
        "method": "proportional stratification by difficulty, largest-remainder rounding",
        "population_counts": difficulty_counts(examples),
        "subset_counts": difficulty_counts(chosen),
        "question_ids": ids,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(ids)} ids to {args.out}: {payload['subset_counts']}")


if __name__ == "__main__":
    main()
