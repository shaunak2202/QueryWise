from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from bird_agent.data import BirdSplit
from bird_agent.executor import execute_sql

# Counts to a billion; takes far longer than any timeout used below.
SLOW_SQL = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1000000000) "
    "SELECT count(*) FROM c"
)


@pytest.fixture
def db(toy_split: BirdSplit) -> Path:
    return toy_split.db_path("toy")


def test_success(db: Path) -> None:
    res = execute_sql(db, "SELECT id, name FROM t ORDER BY id")
    assert res.ok and res.error is None
    assert res.rows == [(1, "a"), (2, "b")]
    assert res.columns == ["id", "name"]


def test_syntax_error_is_reported_not_raised(db: Path) -> None:
    res = execute_sql(db, "SELEC id FROM t")
    assert not res.ok
    assert res.error_kind == "error"
    assert "syntax error" in (res.error or "")


def test_unknown_column(db: Path) -> None:
    res = execute_sql(db, "SELECT nope FROM t")
    assert not res.ok and "no such column" in (res.error or "")


def test_multiple_statements_rejected(db: Path) -> None:
    res = execute_sql(db, "SELECT 1; SELECT 2")
    assert not res.ok


def test_timeout(db: Path) -> None:
    res = execute_sql(db, SLOW_SQL, timeout_s=0.3)
    assert not res.ok
    assert res.timed_out and res.error_kind == "timeout"
    assert res.elapsed_s < 5


def test_read_only(db: Path) -> None:
    res = execute_sql(db, "DELETE FROM t")
    assert not res.ok and "readonly" in (res.error or "").lower()
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM t").fetchone() == (2,)


def test_max_rows_truncates(db: Path) -> None:
    res = execute_sql(db, "SELECT id FROM t ORDER BY id", max_rows=1)
    assert res.ok and res.rows == [(1,)] and res.truncated


def test_missing_db(tmp_path: Path) -> None:
    res = execute_sql(tmp_path / "missing.sqlite", "SELECT 1")
    assert not res.ok and "FileNotFoundError" in (res.error or "")


def test_invalid_utf8_strict_vs_lenient(tmp_path: Path) -> None:
    path = tmp_path / "bad.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE b (s TEXT)")
        conn.execute("INSERT INTO b VALUES (CAST(X'FF61' AS TEXT))")
    strict = execute_sql(path, "SELECT s FROM b")
    assert not strict.ok  # matches sqlite3 defaults used by the official evaluator
    lenient = execute_sql(path, "SELECT s FROM b", lenient_text=True)
    assert lenient.ok and lenient.rows == [("�a",)]
