from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from bird_agent.data import BirdSplit

TOY_EXAMPLES = [
    {
        "question_id": qid,
        "db_id": "toy",
        "question": f"question {qid}",
        "evidence": "",
        "SQL": "SELECT 1",
        "difficulty": diff,
    }
    for qid, diff in enumerate(["simple"] * 6 + ["moderate"] * 3 + ["challenging"] * 1)
]


@pytest.fixture
def toy_split(tmp_path: Path) -> BirdSplit:
    """A miniature BIRD-shaped split on disk: 10 questions over one SQLite DB."""
    split = BirdSplit.locate("dev", tmp_path)
    split.root.mkdir(parents=True)
    split.questions_file.write_text(json.dumps(TOY_EXAMPLES), encoding="utf-8")
    db = split.db_path("toy")
    db.parent.mkdir(parents=True)
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")
        conn.executemany("INSERT INTO t VALUES (?, ?)", [(1, "a"), (2, "b")])
    return split
