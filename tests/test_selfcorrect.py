"""Self-correction loop, driven by a scripted fake LLM (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bird_agent.agent import Agent
from bird_agent.config import AgentConfig, CorrectionConfig, DataConfig, RunConfig
from bird_agent.data import BirdSplit
from bird_agent.run import run
from tests.fakes import FakeLLM

SLOW_SQL = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1000000000) "
    "SELECT count(*) FROM c"
)


def scripted(*replies: str) -> FakeLLM:
    it = iter(replies)
    return FakeLLM(lambda _: f"```sql\n{next(it)}\n```")


def agent_with(llm: FakeLLM, **correction) -> Agent:
    return Agent(llm, AgentConfig(correction=CorrectionConfig(**correction)), exec_timeout_s=0.3)


@pytest.fixture
def db(toy_split: BirdSplit) -> Path:
    return toy_split.db_path("toy")


def test_error_is_fed_back_and_fixed(db: Path) -> None:
    llm = scripted("SELECT nope FROM t", "SELECT id FROM t")
    result = agent_with(llm).answer("q", "", db)
    assert [a.trigger for a in result.attempts] == ["error", None]
    assert result.sql == "SELECT id FROM t" and result.final_attempt == 2
    feedback = llm.calls[1][-1]["content"]
    assert "no such column: nope" in feedback and "SELECT nope FROM t" in feedback
    assert llm.calls[1][-2]["role"] == "assistant"  # conversation continues, not restarted


def test_empty_result_triggers_retry(db: Path) -> None:
    llm = scripted("SELECT id FROM t WHERE name = 'A'", "SELECT id FROM t WHERE name = 'a'")
    result = agent_with(llm).answer("q", "", db)
    assert [a.trigger for a in result.attempts] == ["empty", None]
    assert "returned no rows" in llm.calls[1][-1]["content"]


def test_all_null_triggers_retry(db: Path) -> None:
    llm = scripted("SELECT max(id) FROM t WHERE 0", "SELECT max(id) FROM t")
    result = agent_with(llm).answer("q", "", db)
    assert result.attempts[0].trigger == "all_null"
    assert "(None,)" in llm.calls[1][-1]["content"]


def test_timeout_triggers_retry(db: Path) -> None:
    llm = scripted(SLOW_SQL, "SELECT 1")
    result = agent_with(llm).answer("q", "", db)
    assert result.attempts[0].trigger == "timeout"
    assert "did not finish" in llm.calls[1][-1]["content"]


def test_max_attempts_is_respected(db: Path) -> None:
    llm = scripted("SELECT a FROM t", "SELECT b FROM t", "SELECT c FROM t", "SELECT d FROM t")
    result = agent_with(llm, max_attempts=3).answer("q", "", db)
    assert len(result.attempts) == 3 and len(llm.calls) == 3
    assert result.final_attempt == 3  # nothing executed, so the last attempt is submitted


def test_prefers_executable_empty_over_later_errors(db: Path) -> None:
    llm = scripted("SELECT id FROM t WHERE 0", "SELECT x FROM t", "SELECT y FROM t")
    result = agent_with(llm).answer("q", "", db)
    assert result.final_attempt == 1 and result.sql == "SELECT id FROM t WHERE 0"


def test_repeating_the_same_sql_stops_early(db: Path) -> None:
    llm = scripted("SELECT id FROM t WHERE 0", "SELECT id FROM t WHERE 0", "SELECT 1")
    result = agent_with(llm).answer("q", "", db)
    assert len(result.attempts) == 2


def test_disabled_trigger_does_not_retry(db: Path) -> None:
    llm = scripted("SELECT id FROM t WHERE 0", "SELECT 1")
    result = agent_with(llm, retry_on_empty=False).answer("q", "", db)
    assert len(result.attempts) == 1 and result.attempts[0].trigger is None


def test_no_correction_config_means_single_attempt(db: Path) -> None:
    llm = scripted("SELECT nope FROM t", "SELECT 1")
    result = Agent(llm, AgentConfig()).answer("q", "", db)
    assert len(result.attempts) == 1
    assert result.attempts[0].trigger == "error"  # still logged for analysis


# ---------------------------------------------------------------- runner: fixed / broken


def test_runner_counts_fixed_and_broken(toy_split: BirdSplit, tmp_path: Path) -> None:
    # q0: gold returns an empty result, so the first (empty) attempt is correct, and the retry
    # it triggers breaks it. q1: first attempt errors, the retry fixes it. Others: correct at once.
    data = json.loads(toy_split.questions_file.read_text())
    data[0]["SQL"] = "SELECT id FROM t WHERE 0"
    toy_split.questions_file.write_text(json.dumps(data))
    script = iter(
        ["SELECT id FROM t WHERE 0", "SELECT id FROM t"]  # q0: correct -> broken
        + ["SELECT nope", "SELECT 1"]  # q1: error -> fixed
        + ["SELECT 1"] * 8
    )
    llm = FakeLLM(lambda _: next(script))
    cfg = RunConfig(
        run_name="sc",
        data=DataConfig(data_dir=toy_split.root.parent),
        agent=AgentConfig(correction=CorrectionConfig(max_attempts=3)),
    )
    assert run(cfg, llm=llm, results_dir=tmp_path) == 0
    preds = {
        p["question_id"]: p
        for p in map(json.loads, (tmp_path / "sc" / "predictions.jsonl").read_text().splitlines())
    }
    assert preds[0]["first_attempt_correct"] and not preds[0]["correct"]
    assert not preds[1]["first_attempt_correct"] and preds[1]["correct"]
    sc = json.loads((tmp_path / "sc" / "metrics.json").read_text())["self_correction"]
    assert (sc["fixed"], sc["broken"], sc["net"]) == (1, 1, 0)
    assert sc["fixed_ids"] == [1] and sc["broken_ids"] == [0]
    assert sc["first_attempt_triggers"] == {"empty": 1, "error": 1}
    assert sc["first_attempt"]["correct"] == 9  # 8 simple + q0


def test_gold_never_reaches_feedback(toy_split: BirdSplit, tmp_path: Path) -> None:
    data = json.loads(toy_split.questions_file.read_text())
    for d in data:
        d["SQL"] = "SELECT 'GOLD_MARKER_42'"
    toy_split.questions_file.write_text(json.dumps(data))
    llm = FakeLLM("SELECT nope FROM t")  # always errors, so every question uses all retries
    cfg = RunConfig(
        run_name="leak",
        data=DataConfig(data_dir=toy_split.root.parent),
        agent=AgentConfig(correction=CorrectionConfig(max_attempts=3)),
    )
    run(cfg, llm=llm, results_dir=tmp_path)
    assert len(llm.calls) > 10
    assert not any("GOLD_MARKER_42" in m["content"] for call in llm.calls for m in call)
