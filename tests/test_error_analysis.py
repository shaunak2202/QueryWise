from __future__ import annotations

import json
from pathlib import Path

from bird_agent.data import BirdSplit, load_examples
from bird_agent.error_analysis import (
    CATEGORIES,
    build_case,
    cost_summary,
    label_case,
    parse_label,
    prompt_chars,
    to_json,
)
from tests.fakes import FakeLLM


def test_parse_label_valid_and_invalid() -> None:
    ok = parse_label(1, 'Sure: {"category": "wrong_join", "explanation": "joins on name"}')
    assert (ok.category, ok.explanation) == ("wrong_join", "joins on name")
    bad = parse_label(2, '{"category": "typo", "explanation": "x"}')
    assert bad.category == "other" and "typo" in bad.explanation
    junk = parse_label(3, "no json here")
    assert junk.category == "other"


def test_labeller_sees_gold_and_prediction(toy_split: BirdSplit, tmp_path: Path) -> None:
    ex = load_examples(toy_split)[0]
    pred = {
        "pred_sql": "SELECT name FROM t",
        "linking_eval": {"missed_columns": ["t.id"]},
        "error_trace": None,
    }
    case = build_case(ex, pred, toy_split.db_path("toy"))
    assert "rows=[(1,)]" in case.gold_rows_preview  # toy gold is SELECT 1
    assert "'a'" in case.pred_rows_preview
    llm = FakeLLM('{"category": "schema_linking_miss", "explanation": "t.id missing"}')
    label = label_case(llm, case)
    assert label.category == "schema_linking_miss"
    prompt = llm.calls[0][-1]["content"]
    assert ex.gold_sql in prompt and "t.id" in prompt
    assert all(k in prompt for k in CATEGORIES)


def test_label_records_usage_and_cost_keeps_estimates_apart(
    toy_split: BirdSplit, tmp_path: Path
) -> None:
    ex = load_examples(toy_split)[0]
    pred = {"pred_sql": "SELECT name FROM t", "linking_eval": None, "error_trace": None}
    case = build_case(ex, pred, toy_split.db_path("toy"))
    label = label_case(FakeLLM('{"category": "other", "explanation": "x"}'), case)
    assert (label.prompt_tokens, label.completion_tokens, label.reasoning_tokens) == (100, 20, 5)

    measured = json.loads(to_json(label))
    old = {"question_id": 99, "category": "other", "explanation": "x", "raw": "x"}  # pre-usage
    cases = {99: case}
    prices = {"price_in": 0.15, "price_out": 0.60}

    s = cost_summary([measured], cases, **prices)
    assert s["measured"]["cost_usd"] == (100 * 0.15 + 20 * 0.60) / 1e6
    assert s["estimated"] is None

    s = cost_summary([measured, old], cases, **prices)
    assert s["measured"]["n_calls"] == 1 and "cost_usd" not in s["estimated"]

    calib = {"method": "m", "prompt_tokens_per_char": 0.25, "completion_tokens_per_call_mean": 40}
    s = cost_summary([measured, old], cases, **prices, calibration=calib)
    est = s["estimated"]
    assert est["is_estimate"] and est["n_calls"] == 1
    assert est["prompt_tokens"] == round(0.25 * prompt_chars(case))
    assert est["completion_tokens"] == 40
    assert s["measured"]["cost_usd"] == (100 * 0.15 + 20 * 0.60) / 1e6  # unchanged by estimate


def test_review_shares_are_reweighted_to_all_failures() -> None:
    from bird_agent.error_analysis import review_adjusted_shares

    counts = dict.fromkeys(CATEGORIES, 0) | {"wrong_join": 90, "other": 10}
    # 3 of 4 reviewed wrong_join rows confirmed; both reviewed "other" rows were really joins.
    reviewed = [("wrong_join", "wrong_join")] * 3 + [("wrong_join", "wrong_aggregation")]
    reviewed += [("other", "wrong_join")] * 2
    s = review_adjusted_shares(counts, reviewed)
    assert abs(s["wrong_join"] - (0.9 * 0.75 + 0.1)) < 1e-12
    assert abs(s["wrong_aggregation"] - 0.9 * 0.25) < 1e-12
    assert s["other"] == 0.0 and abs(sum(s.values()) - 1) < 1e-12
    # A category with failures but no reviewed row leaves the estimate undefined.
    assert review_adjusted_shares(counts, reviewed[:4])["wrong_join"] is None


def test_review_ci_brackets_estimate_and_collapses_without_variation() -> None:
    from bird_agent.error_analysis import review_adjusted_ci95, review_adjusted_shares

    counts = dict.fromkeys(CATEGORIES, 0) | {"wrong_join": 90, "other": 10}
    reviewed = [("wrong_join", "wrong_join")] * 3 + [("wrong_join", "wrong_aggregation")]
    reviewed += [("other", "wrong_join")] * 2
    ci = review_adjusted_ci95(counts, reviewed, resamples=2000)
    est = review_adjusted_shares(counts, reviewed)
    assert ci["wrong_join"][0] <= est["wrong_join"] <= ci["wrong_join"][1]
    assert ci["wrong_join"][0] < ci["wrong_join"][1]
    # "other" rows are all relabelled wrong_join, so the "other" share is 0 in every resample.
    assert ci["other"] == [0.0, 0.0]
