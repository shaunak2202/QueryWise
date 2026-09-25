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
