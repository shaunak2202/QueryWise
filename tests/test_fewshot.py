"""Few-shot retrieval from train: correctness and, above all, no dev leakage."""

from __future__ import annotations

from pathlib import Path

import pytest

from bird_agent.agent import Agent
from bird_agent.config import AgentConfig, FewShotConfig
from bird_agent.data import BirdSplit, load_examples
from bird_agent.embed import HashingEmbedder
from bird_agent.fewshot import (
    DEFAULT_TRAIN_FILE,
    FewShotRetriever,
    LeakageError,
    TrainExample,
    format_examples,
    leakage_check,
    load_train,
)
from bird_agent.prompts import zero_shot_messages
from tests.fakes import FakeLLM

TRAIN = [
    TrainExample("movies", "How many movies were released in 1999?", "", "SELECT count(*) FROM m"),
    TrainExample("movies", "How many movies were released in 1999?", "", "SELECT 1"),  # dup
    TrainExample("shop", "List customers from Paris", "", "SELECT name FROM c WHERE city='Paris'"),
    TrainExample("shop", "Average order value per customer", "", "SELECT avg(v) FROM o"),
]


def retriever(tmp_path: Path, **kw) -> FewShotRetriever:
    return FewShotRetriever(
        HashingEmbedder(),
        TRAIN,
        eval_db_ids=kw.get("eval_db_ids", {"toy"}),
        eval_questions=kw.get("eval_questions", {"question 0"}),
        cache_dir=tmp_path,
    )


def test_refuses_shared_database(tmp_path: Path) -> None:
    with pytest.raises(LeakageError, match="shop"):
        retriever(tmp_path, eval_db_ids={"shop"})


def test_refuses_shared_question(tmp_path: Path) -> None:
    with pytest.raises(LeakageError):
        retriever(tmp_path, eval_questions={"list customers   from PARIS"})


def test_retrieves_most_similar_and_dedupes(tmp_path: Path) -> None:
    r = retriever(tmp_path)
    assert len(r.examples) == 3
    top = r.retrieve("How many movies were released in 2001?", "", k=1)
    assert top[0].db_id == "movies"
    assert len(r.retrieve("anything", "", k=10)) == 3


def test_prompt_unchanged_without_examples() -> None:
    a = zero_shot_messages("S", "Q", "E")
    b = zero_shot_messages("S", "Q", "E", examples=None)
    assert a == b
    c = zero_shot_messages("S", "Q", "E", examples=format_examples(TRAIN[:1]))
    assert c[-1]["content"].endswith(a[-1]["content"])
    assert "OTHER databases" in c[-1]["content"]


def test_agent_puts_train_examples_in_prompt(toy_split: BirdSplit, tmp_path: Path) -> None:
    llm = FakeLLM("SELECT 1")
    cfg = AgentConfig(fewshot=FewShotConfig(k=2))
    agent = Agent(llm, cfg, fewshot=retriever(tmp_path))
    result = agent.answer("How many movies in 1999?", "", toy_split.db_path("toy"))
    prompt = llm.calls[0][-1]["content"]
    assert "SELECT count(*) FROM m" in prompt
    assert len(result.fewshot_examples) == 2


def test_agent_requires_retriever_when_configured() -> None:
    with pytest.raises(ValueError, match="FewShotRetriever"):
        Agent(FakeLLM("x"), AgentConfig(fewshot=FewShotConfig()))


@pytest.mark.skipif(
    not (DEFAULT_TRAIN_FILE.exists() and BirdSplit.locate("dev").questions_file.exists()),
    reason="BIRD train/dev not downloaded",
)
def test_real_train_split_has_no_dev_leakage(tmp_path: Path) -> None:
    dev = load_examples("dev")
    train = load_train()
    assert {t.db_id for t in train}.isdisjoint({d.db_id for d in dev})
    # Building the real retriever runs the full leakage check (hashing embedder keeps it fast).
    FewShotRetriever(
        HashingEmbedder(),
        train,
        eval_db_ids={d.db_id for d in dev},
        eval_questions={d.question for d in dev},
        cache_dir=tmp_path,
    )


def test_leakage_check_reports_overlaps() -> None:
    ok = leakage_check(TRAIN, {"toy"}, {"question 0"})
    assert ok["passed"] and ok["db_overlap"] == [] and ok["question_overlap"] == 0
    assert (ok["n_train"], ok["n_train_dbs"]) == (4, 2)
    bad = leakage_check(TRAIN, {"shop"}, {"HOW many movies were released in 1999?"})
    assert not bad["passed"] and bad["db_overlap"] == ["shop"] and bad["question_overlap"] == 2
