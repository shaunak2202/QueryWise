from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_readme", ROOT / "scripts" / "build_readme.py")
assert spec and spec.loader
build_readme = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_readme)


def test_unmeasured_rows_are_tbd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_readme, "RESULTS", tmp_path)
    text = build_readme.render()
    assert "TBD" in text
    assert not any(ch.isdigit() for ch in build_readme.row("Baseline", "missing_run"))


def test_numbers_come_from_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_readme, "RESULTS", tmp_path)
    block = {"n": 4, "correct": 1, "ex": 0.25, "ci95": [0.0, 0.75]}
    metrics = {
        "complete": False,
        "n_done": 4,
        "n_expected": 5,
        "env_consistent": False,
        "n_llm_errors": 0,
        "overall": block,
        "by_difficulty": {"simple": block, "moderate": block, "challenging": block},
        "latency_s": {"mean": 1.23, "p95": 2.5},
        "tokens_per_question": {"total_mean": 1500.0},
        "cost_usd": {"per_question_mean": 0.0003},
    }
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "metrics.json").write_text(json.dumps(metrics))
    line = build_readme.row("Baseline", "r")
    assert "25.0 [0.0, 75.0]" in line and "partial: 4/5" in line and "env inconsistent" in line
    assert "1,500" in line and "0.00030" in line


def test_recall_table_is_computed_from_per_question_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_readme, "RESULTS", tmp_path)
    subset = tmp_path / "dev_100.json"
    subset.write_text(json.dumps({"question_ids": [1]}))
    monkeypatch.setattr(build_readme, "TUNING_SUBSET", subset)
    le = tmp_path / "linking_eval"
    le.mkdir()

    def row(qid: int, missed: list[str]) -> str:
        return json.dumps(
            {
                "question_id": qid,
                "gold_tables": ["t"],
                "gold_columns": ["t.a", "t.b"],
                "missed_tables": [],
                "missed_columns": missed,
                "n_kept_columns": 5,
                "n_schema_columns": 10,
            }
        )

    (le / "per_question_k5_all.jsonl").write_text(row(1, []) + "\n" + row(2, ["t.b"]) + "\n")
    summary = {
        "table_recall_all_kept": 1.0,
        "column_recall_all_kept": 1.0,
        "column_recall_micro": 1.0,
        "kept_columns_mean": 5.0,
        "kept_fraction_mean": 0.5,
    }
    sweep = {"git_commit": "abc1234", "git_dirty": False, "sweep": [{"top_k": 5, "signals": "all"}]}
    sweep["sweep"][0] |= {"dev_100": summary, "dev_heldout_1434": summary}
    (le / "linking_sweep.json").write_text(json.dumps(sweep))

    text = "\n".join(build_readme.linking_section())
    assert "| 5 | all | dev_heldout_1434 | 100.0 | 0.0 | 50.0 |" in text  # from the file
    # The sweep's held-out summary (100% columns) disagrees with the file, so it is flagged.
    assert "disagree" in text and "k5_all/dev_heldout_1434" in text
    assert "k5_all/dev_100" not in text


def test_row_label_comes_from_run_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_readme, "RESULTS", tmp_path)
    (tmp_path / "r").mkdir()
    agent = {
        "schema_format": "annotated",
        "descriptions": True,
        "sample_values": True,
        "linking": {"top_k": 20},
        "correction": {"max_attempts": 3},
        "fewshot": {"k": 3},
    }
    (tmp_path / "r" / "config.yaml").write_text(json.dumps({"agent": agent}))  # JSON is YAML
    assert build_readme.describe("r") == (
        "annotated schema + column docs + schema linking (top-20) + self-correction (≤3 "
        "attempts) + few-shot (k=3, train)"
    )
    (tmp_path / "r" / "config.yaml").write_text(json.dumps({"agent": {"strategy": "zero_shot"}}))
    assert build_readme.describe("r") == "raw DDL"
    assert build_readme.row("stack", "r").startswith("| stack: raw DDL | TBD |")
    assert build_readme.describe("missing") is None


def test_leakage_line_prefers_run_time_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_readme, "RESULTS", tmp_path)
    for run in ("a", "b", "c"):
        (tmp_path / run).mkdir()
    rec = {"sessions": [{"fewshot_leakage_check": {"passed": True}}]}
    (tmp_path / "a" / "env.json").write_text(json.dumps(rec))
    (tmp_path / "b" / "env.json").write_text(json.dumps({"sessions": [{}]}))
    (tmp_path / "b" / "leakage_check.json").write_text(json.dumps({"passed": True}))
    (tmp_path / "c" / "env.json").write_text(json.dumps({"sessions": [{}]}))
    line = build_readme.leakage_line(["a", "b", "c"])
    assert "`a` passed (`results/a/env.json`)" in line
    assert "`b` passed (`results/b/leakage_check.json`, checked post hoc)" in line
    assert "`c` unknown (not recorded)" in line


def test_error_analysis_section_from_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_readme, "RESULTS", tmp_path)
    assert build_readme.error_analysis_section("r") == ["**Error analysis** (`r`): TBD"]
    d = tmp_path / "error_analysis" / "r"
    d.mkdir(parents=True)
    report = {
        "n_failures": 4,
        "n_llm_labelled": 4,
        "labeller_models": ["m"],
        "reviewers": ["claude (model, not human)"],
        "n_reviewed": 2,
        "review_llm_agreement": 0.5,
        "llm_category_counts": {"wrong_join": 3, "other": 1},
        "review_adjusted_category_shares": {"wrong_join": 0.25, "other": 0.75},
    }
    (d / "report.json").write_text(json.dumps(report))
    text = "\n".join(build_readme.error_analysis_section("r"))
    assert "spot-checked by claude (model, not human), agreeing with the LLM label on 50.0%" in text
    assert "| wrong_join | 3 | 75.0 | 25.0 |" in text and "| other | 1 | 25.0 | 75.0 |" in text


def test_official_rescore_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_readme, "RESULTS", tmp_path)
    assert build_readme.official_rescore_line() == ""
    d = tmp_path / "_official_rescore"
    d.mkdir()
    (d / "a.json").write_text(
        json.dumps({"run": "a", "disagreements": [], "disagreements_under_parallel_load": [7]})
    )
    (d / "b.json").write_text(json.dumps({"run": "b", "disagreements": [1, 2]}))
    line = build_readme.official_rescore_line()
    assert "in 1 of 2 full-dev runs" in line
    assert "1 question timed out only under parallel load" in line
    assert "disagreements remain in `b` (2)" in line
