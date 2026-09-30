from __future__ import annotations

from pathlib import Path

from bird_agent.data import BirdSplit, load_examples
from bird_agent.error_analysis import CATEGORIES, build_case, label_case, parse_label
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
