"""End-to-end runner tests on the toy split with a fake LLM."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from bird_agent.config import AgentConfig, DataConfig, FewShotConfig, RunConfig
from bird_agent.data import BirdSplit
from bird_agent.run import EXIT_RATE_LIMITED, run
from tests.fakes import FakeLLM


def make_cfg(split: BirdSplit, **data) -> RunConfig:
    return RunConfig(
        run_name="toy_run",
        data=DataConfig(data_dir=split.root.parent, **data),
    )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_writes_all_artifacts(toy_split: BirdSplit, tmp_path: Path) -> None:
    llm = FakeLLM("```sql\nSELECT 1\n```")
    assert run(make_cfg(toy_split), llm=llm, results_dir=tmp_path) == 0

    run_dir = tmp_path / "toy_run"
    assert {p.name for p in run_dir.iterdir()} == {
        "config.yaml",
        "env.json",
        "predictions.jsonl",
        "metrics.json",
    }
    preds = read_jsonl(run_dir / "predictions.jsonl")
    assert len(preds) == 10 and all(p["correct"] for p in preds)  # toy gold SQL is SELECT 1
    assert preds[0]["attempts"][0]["sql"] == "SELECT 1"
    env = json.loads((run_dir / "env.json").read_text())
    assert env["model"] == "openai/gpt-oss-120b" and "git_dirty" in env
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["complete"] and metrics["overall"]["ex"] == 1.0


def test_gold_sql_never_reaches_the_prompt(toy_split: BirdSplit, tmp_path: Path) -> None:
    # Make gold SQL distinctive, then check no prompt contains it.
    data = json.loads(toy_split.questions_file.read_text())
    for d in data:
        d["SQL"] = "SELECT 'GOLD_MARKER_42'"
    toy_split.questions_file.write_text(json.dumps(data))
    llm = FakeLLM("```sql\nSELECT 1\n```")
    run(make_cfg(toy_split), llm=llm, results_dir=tmp_path)
    assert llm.calls
    assert not any("GOLD_MARKER_42" in m["content"] for call in llm.calls for m in call)


def test_rate_limit_stop_then_resume(toy_split: BirdSplit, tmp_path: Path) -> None:
    cfg = make_cfg(toy_split)
    first = FakeLLM("```sql\nSELECT 1\n```", quota=4)
    assert run(cfg, llm=first, results_dir=tmp_path) == EXIT_RATE_LIMITED
    pred_path = tmp_path / "toy_run" / "predictions.jsonl"
    assert len(read_jsonl(pred_path)) == 4
    assert not json.loads((tmp_path / "toy_run" / "metrics.json").read_text())["complete"]

    second = FakeLLM("```sql\nSELECT 1\n```")
    assert run(cfg, llm=second, results_dir=tmp_path) == 0
    assert len(second.calls) == 6  # only the unfinished questions
    ids = [p["question_id"] for p in read_jsonl(pred_path)]
    assert sorted(ids) == list(range(10))
    env = json.loads((tmp_path / "toy_run" / "env.json").read_text())
    assert len(env["sessions"]) == 2


def test_refuses_to_mix_configs(toy_split: BirdSplit, tmp_path: Path) -> None:
    run(make_cfg(toy_split, limit=2), llm=FakeLLM("SELECT 1"), results_dir=tmp_path)
    assert run(make_cfg(toy_split, limit=3), llm=FakeLLM("SELECT 1"), results_dir=tmp_path) == 2


def test_wrong_and_broken_sql_scored_incorrect(toy_split: BirdSplit, tmp_path: Path) -> None:
    replies = iter(["SELECT 2", "SELECT nope FROM t"] + ["SELECT 1"] * 8)
    run(make_cfg(toy_split), llm=FakeLLM(lambda _: next(replies)), results_dir=tmp_path)
    preds = read_jsonl(tmp_path / "toy_run" / "predictions.jsonl")
    assert [p["correct"] for p in preds[:3]] == [False, False, True]
    assert "no such column" in preds[1]["error_trace"]


def test_fewshot_run_records_leakage_guard(
    toy_split: BirdSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bird_agent.run as run_mod

    monkeypatch.setattr(run_mod, "CACHE_DIR", tmp_path / "cache")
    train = tmp_path / "train.json"
    train.write_text(
        json.dumps([{"db_id": "shop", "question": "List customers", "evidence": "", "SQL": "S"}])
    )
    cfg = make_cfg(toy_split).model_copy(
        update={
            "agent": AgentConfig(
                fewshot=FewShotConfig(k=1, embedder="hashing-64", train_file=train)
            )
        }
    )
    assert run(cfg, llm=FakeLLM("```sql\nSELECT 1\n```"), results_dir=tmp_path / "r") == 0
    env = json.loads((tmp_path / "r" / "toy_run" / "env.json").read_text())
    rec = env["sessions"][0]["fewshot_leakage_check"]
    assert rec["passed"] and rec["db_overlap"] == [] and rec["question_overlap"] == 0
    assert rec["n_train"] == 1 and rec["n_eval_dbs"] == 1
    assert rec["train_sha256"] == hashlib.sha256(train.read_bytes()).hexdigest()
