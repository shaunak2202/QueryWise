from __future__ import annotations

import pytest

from bird_agent.metrics import bootstrap_ci, compute_metrics
from bird_agent.prompts import extract_sql, zero_shot_messages


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("```sql\nSELECT a FROM t;\n```", "SELECT a FROM t"),
        ("Here:\n```SQL\nSELECT 1\n```\nfixed:\n```sql\nSELECT 2;\n```", "SELECT 2"),
        ("```\nSELECT 3\n```", "SELECT 3"),
        ("The answer is SELECT x FROM y;", "SELECT x FROM y"),
        ("WITH a AS (SELECT 1) SELECT * FROM a", "WITH a AS (SELECT 1) SELECT * FROM a"),
    ],
)
def test_extract_sql(text: str, expected: str) -> None:
    assert extract_sql(text) == expected


def test_zero_shot_prompt_contains_parts() -> None:
    msgs = zero_shot_messages("CREATE TABLE t (a INT)", "How many?", "")
    user = msgs[-1]["content"]
    assert "CREATE TABLE t" in user and "How many?" in user and "(none)" in user


def test_bootstrap_ci_brackets_mean() -> None:
    lo, hi = bootstrap_ci([1] * 60 + [0] * 40)
    assert lo < 0.6 < hi
    assert lo > 0.48 and hi < 0.72
    assert bootstrap_ci([1, 1, 1]) == (1.0, 1.0)
    assert bootstrap_ci([]) is None


def _pred(qid: int, diff: str, correct: bool, status: str = "done") -> dict:
    attempts = [
        {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "reasoning_tokens": 50,
            "rate_limit_wait_s": 1.0,
            "exec_ok": True,
        }
    ]
    return {
        "question_id": qid,
        "difficulty": diff,
        "correct": correct,
        "status": status,
        "attempts": attempts if status == "done" else [],
        "wall_s": 3.0 if status == "done" else 0.0,
    }


def test_compute_metrics() -> None:
    preds = [
        _pred(0, "simple", True),
        _pred(1, "simple", False),
        _pred(2, "moderate", True),
        _pred(3, "challenging", False, status="llm_error"),
        _pred(1, "simple", True),  # a later line for the same id wins (e.g. --retry-errors)
    ]
    m = compute_metrics(preds, expected_ids=[0, 1, 2, 3, 4], price_in=0.15, price_out=0.60)
    assert m["n_done"] == 4 and not m["complete"] and m["n_llm_errors"] == 1
    assert m["overall"]["correct"] == 3 and m["overall"]["ex"] == 0.75
    assert m["by_difficulty"]["challenging"] == {"n": 1, "correct": 0, "ex": 0.0, "ci95": [0, 0]}
    assert m["latency_s"]["mean"] == pytest.approx(2.0)  # 3.0 wall - 1.0 rate-limit wait
    assert m["tokens_per_question"]["total_mean"] == 1200
    assert m["cost_usd"]["per_question_mean"] == pytest.approx((1000 * 0.15 + 200 * 0.60) / 1e6)
