"""Our scorer must agree with BIRD's official evaluator, case by case."""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path
from types import ModuleType

import pytest

from bird_agent.data import BirdSplit, load_examples, load_id_file
from bird_agent.scorer import score_prediction

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "third_party" / "bird_eval" / "evaluation.py"


def load_official() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bird_official_eval", OFFICIAL)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


official = load_official()


def official_score(pred: str, gold: str, db: Path, timeout: float = 30.0) -> int:
    return official.execute_model(pred, gold, str(db), 0, timeout)["res"]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    # Fresh per test: the official evaluator opens databases read-write, so a destructive
    # "prediction" (the DROP TABLE case) really modifies the file it runs against.
    path = tmp_path / "s.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE p (id INTEGER PRIMARY KEY, name TEXT, team TEXT, score REAL);
            INSERT INTO p VALUES (1,'ann','red',1.5),(2,'bob','red',2.0),
                                 (3,'cid','blue',NULL),(4,'dee','blue',2.0);
            """
        )
    return path


GOLD = "SELECT name FROM p WHERE team = 'red'"

CASES = [
    # (predicted, gold, expected) -- expected is what the official script returns
    (GOLD, GOLD, 1),
    ("SELECT name FROM p WHERE team = 'red' ORDER BY name DESC", GOLD, 1),  # order ignored
    ("SELECT name FROM p WHERE id IN (1, 2, 1)", GOLD, 1),
    ("SELECT name FROM p WHERE team = 'red' UNION ALL SELECT 'ann'", GOLD, 1),  # duplicates ignored
    ("SELECT name, team FROM p WHERE team = 'red'", GOLD, 0),  # extra column
    ("SELECT name FROM p", GOLD, 0),  # superset of rows
    ("SELECT name FROM p WHERE 0", GOLD, 0),  # empty result
    ("SELECT nme FROM p", GOLD, 0),  # execution error
    ("DROP TABLE p", GOLD, 0),  # ours: read-only error; official: drops the table, gold then fails
    ("SELECT name FROM p WHERE team='red'; SELECT 1", GOLD, 0),  # two statements
    ("SELECT score FROM p WHERE id = 3", "SELECT NULL", 1),  # NULL == NULL in sets
    ("SELECT 2", "SELECT 2.0", 1),  # int vs float compare equal in Python sets
    ("SELECT '2'", "SELECT 2", 0),  # text vs integer do not
    ("SELECT 1.0 / 3", "SELECT CAST(1 AS REAL) / 3", 1),
    ("SELECT round(1.0 / 3, 4)", "SELECT 1.0 / 3", 0),  # no float tolerance in official EX
    ("SELECT team FROM p GROUP BY team", "SELECT DISTINCT team FROM p", 1),
    ("SELECT name FROM p WHERE team = 'red'", "SELECT broken FROM", 0),  # gold fails
]


@pytest.mark.parametrize(("pred", "gold", "expected"), CASES)
def test_matches_official(db: Path, pred: str, gold: str, expected: int) -> None:
    ours = score_prediction(db, pred, gold)
    theirs = official_score(pred, gold, db)
    assert theirs == expected, "test case expectation is wrong about the official script"
    assert int(ours.correct) == theirs


def test_official_evaluator_can_mutate_db_but_ours_cannot(db: Path) -> None:
    """Documents a deliberate divergence (docs/decisions.md D8)."""
    assert not score_prediction(db, "DROP TABLE p", GOLD).correct
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM p").fetchone() == (4,)
    official_score("DROP TABLE p", GOLD, db)
    with sqlite3.connect(db) as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("SELECT count(*) FROM p")


def test_timeout_scores_zero_like_official(db: Path) -> None:
    slow = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 100000000) "
        "SELECT count(*) FROM c"
    )
    ours = score_prediction(db, slow, slow, timeout_s=0.5)
    assert not ours.correct and ours.pred_timed_out
    assert official_score(slow, slow, db, timeout=0.5) == 0


SUBSET = ROOT / "data" / "subsets" / "dev_100.json"
BIRD_DEV = BirdSplit.locate("dev")


@pytest.mark.skipif(not BIRD_DEV.questions_file.exists(), reason="BIRD dev not downloaded")
def test_matches_official_on_bird_dev_sample() -> None:
    """On real dev questions: gold-vs-gold, and gold vs. a perturbed prediction for each."""
    examples = load_examples(BIRD_DEV, ids=load_id_file(SUBSET))[:40]
    for ex in examples:
        db = BIRD_DEV.db_path(ex.db_id)
        for pred in (ex.gold_sql, f"SELECT * FROM ({ex.gold_sql}) LIMIT 1", "SELECT 1"):
            ours = int(score_prediction(db, pred, ex.gold_sql).correct)
            assert ours == official_score(pred, ex.gold_sql, db), (ex.question_id, pred)
