"""Aggregate ``predictions.jsonl`` into ``metrics.json``.

Everything here is recomputable from the predictions file:

    python -m bird_agent.metrics results/<run_name>
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bird_agent.data import DIFFICULTIES

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def bootstrap_ci(
    outcomes: Sequence[bool | int],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = 0.95,
) -> tuple[float, float] | None:
    """Percentile bootstrap CI for a mean of 0/1 outcomes (questions resampled with replacement)."""
    x = np.asarray(outcomes, dtype=float)
    if x.size == 0:
        return None
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(resamples, x.size))].mean(axis=1)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return float(lo), float(hi)


def accuracy_block(outcomes: Sequence[bool]) -> dict[str, Any]:
    n = len(outcomes)
    correct = int(sum(outcomes))
    ci = bootstrap_ci(outcomes)
    return {
        "n": n,
        "correct": correct,
        "ex": correct / n if n else None,
        "ci95": list(ci) if ci else None,
    }


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def compute_metrics(
    predictions: list[dict[str, Any]],
    *,
    expected_ids: Sequence[int],
    price_in: float,
    price_out: float,
) -> dict[str, Any]:
    by_id = {p["question_id"]: p for p in predictions}
    done = [by_id[i] for i in expected_ids if i in by_id]
    scored = [p for p in done if p["status"] == "done"]

    per_tier = {
        tier: accuracy_block([p["correct"] for p in done if p["difficulty"] == tier])
        for tier in DIFFICULTIES
    }

    def tokens(p: dict, key: str) -> int:
        return sum(a[key] for a in p["attempts"])

    prompt_toks = [tokens(p, "prompt_tokens") for p in scored]
    completion_toks = [tokens(p, "completion_tokens") for p in scored]
    reasoning_toks = [tokens(p, "reasoning_tokens") for p in scored]
    # Latency excludes client-side rate-limit sleeps: those measure our API quota, not the agent.
    latency = [p["wall_s"] - sum(a["rate_limit_wait_s"] for a in p["attempts"]) for p in scored]
    calls = [len(p["attempts"]) for p in scored]
    cost = [
        (pt * price_in + ct * price_out) / 1e6
        for pt, ct in zip(prompt_toks, completion_toks, strict=True)
    ]

    final_error = [p for p in scored if p["attempts"] and not p["attempts"][-1]["exec_ok"]]
    return {
        "n_expected": len(expected_ids),
        "n_done": len(done),
        "complete": len(done) == len(expected_ids),
        "n_llm_errors": sum(p["status"] != "done" for p in done),
        # EX counts every expected-and-finished question; LLM errors count as incorrect.
        "overall": accuracy_block([p["correct"] for p in done]),
        "by_difficulty": per_tier,
        "final_sql_exec_error_rate": len(final_error) / len(scored) if scored else None,
        "latency_s": {
            "mean": float(np.mean(latency)) if latency else None,
            "p95": _pct(latency, 95),
        },
        "tokens_per_question": {
            "prompt_mean": float(np.mean(prompt_toks)) if scored else None,
            "completion_mean": float(np.mean(completion_toks)) if scored else None,
            "reasoning_mean": float(np.mean(reasoning_toks)) if scored else None,
            "total_mean": float(np.mean(np.add(prompt_toks, completion_toks))) if scored else None,
            "total_p95": _pct(list(np.add(prompt_toks, completion_toks)), 95),
        },
        "llm_calls_per_question_mean": float(np.mean(calls)) if calls else None,
        "cost_usd": {
            "per_question_mean": float(np.mean(cost)) if cost else None,
            "total": float(np.sum(cost)) if cost else 0.0,
            "price_input_per_mtok": price_in,
            "price_output_per_mtok": price_out,
        },
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "method": "percentile",
        },
    }


def read_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    from bird_agent.run import recompute_metrics

    parser = argparse.ArgumentParser(description="Recompute metrics.json for a run directory.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    metrics = recompute_metrics(args.run_dir)
    print(json.dumps(metrics["overall"], indent=2))


if __name__ == "__main__":
    main()
