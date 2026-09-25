"""Execution accuracy, reimplementing BIRD's official evaluator.

Official logic (``third_party/bird_eval/evaluation.py``, ``execute_sql`` + ``execute_model``):

1. open the question's SQLite database,
2. execute the predicted SQL and ``fetchall()``, then the gold SQL and ``fetchall()``,
3. correct iff ``set(predicted_rows) == set(gold_rows)``,
4. a timeout (default 30 s) covers steps 1-3 together; any exception or timeout scores 0.

We reproduce the same order and the same combined time budget. The only difference is mechanism:
the timeout aborts the query inside SQLite instead of killing a thread (``func_timeout``), which
is what makes it safe to run in-process. ``tests/test_scorer.py`` checks agreement with the
vendored official function case by case.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from bird_agent.executor import execute_sql

OFFICIAL_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class Score:
    correct: bool
    pred_error: str | None
    gold_error: str | None
    pred_timed_out: bool
    n_pred_rows: int | None
    n_gold_rows: int | None


def score_prediction(
    db_path: Path, predicted_sql: str, gold_sql: str, *, timeout_s: float = OFFICIAL_TIMEOUT_S
) -> Score:
    pred = execute_sql(db_path, predicted_sql, timeout_s=timeout_s)
    if not pred.ok:
        return Score(False, pred.error, None, pred.timed_out, None, None)

    remaining = timeout_s - pred.elapsed_s
    if remaining <= 0:
        return Score(False, "Query exceeded the timeout", None, True, len(pred.rows), None)
    gold = execute_sql(db_path, gold_sql, timeout_s=remaining)
    if not gold.ok:
        # Official behaviour: the pair scores 0 if gold fails or the shared budget runs out.
        return Score(False, None, gold.error, False, len(pred.rows), None)

    correct = set(pred.rows) == set(gold.rows)
    return Score(correct, None, None, False, len(pred.rows), len(gold.rows))
