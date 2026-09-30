"""Paired comparison of two runs on the questions both answered.

    python scripts/compare_runs.py baseline_dev100 schemalink_dev100 [more runs ...]

Every run after the first is compared with the first. Because runs share questions, the right
test is paired: we report questions fixed / broken, the EX difference with a paired percentile
bootstrap 95% CI, and an exact two-sided McNemar p-value. Written to results/comparisons/.
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "comparisons"


def load_correct(run: str) -> dict[int, bool]:
    out: dict[int, bool] = {}
    with (RESULTS / run / "predictions.jsonl").open() as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                out[p["question_id"]] = bool(p["correct"])  # later lines win, as in metrics
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(resamples, len(a)))
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(lo), float(hi)


def compare(base: str, other: str) -> dict:
    ca, cb = load_correct(base), load_correct(other)
    ids = sorted(set(ca) & set(cb))
    a = np.array([ca[i] for i in ids], dtype=float)
    b = np.array([cb[i] for i in ids], dtype=float)
    fixed = [i for i in ids if not ca[i] and cb[i]]
    broken = [i for i in ids if ca[i] and not cb[i]]
    lo, hi = paired_bootstrap(a, b)
    return {
        "base": base,
        "other": other,
        "n_common": len(ids),
        "ex_base": float(a.mean()),
        "ex_other": float(b.mean()),
        "diff": float(b.mean() - a.mean()),
        "diff_ci95_paired_bootstrap": [lo, hi],
        "fixed": len(fixed),
        "broken": len(broken),
        "mcnemar_exact_p": mcnemar_exact(len(fixed), len(broken)),
        "fixed_ids": fixed,
        "broken_ids": broken,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    base, others = args.runs[0], args.runs[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    for other in others:
        r = compare(base, other)
        (OUT / f"{base}__vs__{other}.json").write_text(json.dumps(r, indent=2) + "\n")
        lo, hi = r["diff_ci95_paired_bootstrap"]
        print(
            f"{other:28} vs {base}: n={r['n_common']} diff={100 * r['diff']:+.1f} pts "
            f"[{100 * lo:+.1f}, {100 * hi:+.1f}] fixed={r['fixed']} broken={r['broken']} "
            f"McNemar p={r['mcnemar_exact_p']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
