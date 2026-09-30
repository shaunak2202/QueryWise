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
    linked = [p for p in scored if "linking_eval" in p]
    return {
        "schema_linking": linking_summary(linked) if linked else None,
        "self_correction": correction_summary(scored),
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


def correction_summary(preds: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Effect of retries, measured against each question's own first attempt."""
    preds = [p for p in preds if "first_attempt_correct" in p]
    if not preds:
        return None
    first_triggers: dict[str, int] = {}
    for p in preds:
        t = p["attempts"][0].get("trigger")
        if t:
            first_triggers[t] = first_triggers.get(t, 0) + 1
    retried = [p for p in preds if len(p["attempts"]) > 1]
    fixed = [p["question_id"] for p in preds if p["correct"] and not p["first_attempt_correct"]]
    broken = [p["question_id"] for p in preds if not p["correct"] and p["first_attempt_correct"]]
    return {
        "n": len(preds),
        # Same questions for both, so first -> final is a like-for-like comparison.
        "first_attempt": accuracy_block([p["first_attempt_correct"] for p in preds]),
        "final_attempt": accuracy_block([p["correct"] for p in preds]),
        "first_attempt_triggers": first_triggers,
        "n_retried": len(retried),
        "attempts_mean": float(np.mean([len(p["attempts"]) for p in preds])),
        "fixed": len(fixed),
        "broken": len(broken),
        "net": len(fixed) - len(broken),
        "fixed_ids": fixed,
        "broken_ids": broken,
        "final_still_triggered": sum(
            1
            for p in preds
            if p["attempts"][(p.get("final_attempt") or len(p["attempts"])) - 1].get("trigger")
        ),
    }


def linking_summary(preds: list[dict[str, Any]]) -> dict[str, Any]:
    """Schema-linking recall against the tables/columns referenced by gold SQL."""
    evals = [p["linking_eval"] for p in preds]
    n_gold_cols = sum(len(e["gold_columns"]) for e in evals)
    full = [p["correct"] for p in preds if not p["linking_eval"]["missed_columns"]]
    partial = [p["correct"] for p in preds if p["linking_eval"]["missed_columns"]]
    return {
        "n": len(evals),
        "table_recall_all_kept": sum(not e["missed_tables"] for e in evals) / len(evals),
        "column_recall_all_kept": sum(not e["missed_columns"] for e in evals) / len(evals),
        "column_recall_micro": (
            1 - sum(len(e["missed_columns"]) for e in evals) / n_gold_cols if n_gold_cols else None
        ),
        "kept_columns_mean": float(np.mean([e["n_kept_columns"] for e in evals])),
        "kept_fraction_mean": float(
            np.mean([e["n_kept_columns"] / e["n_schema_columns"] for e in evals])
        ),
        # EX split by whether linking kept every gold column (a miss need not be fatal).
        "ex_when_all_gold_columns_kept": accuracy_block(full),
        "ex_when_some_gold_column_missed": accuracy_block(partial),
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
