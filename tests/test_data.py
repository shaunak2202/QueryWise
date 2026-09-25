from __future__ import annotations

import json
from pathlib import Path

import pytest

from bird_agent.data import BirdSplit, difficulty_counts, load_examples, load_id_file

SUBSET_FILE = Path(__file__).resolve().parents[1] / "data" / "subsets" / "dev_100.json"


def test_load_all(toy_split: BirdSplit) -> None:
    examples = load_examples(toy_split)
    assert len(examples) == 10
    assert examples[0].gold_sql == "SELECT 1"
    assert toy_split.db_path("toy").exists()


def test_limit(toy_split: BirdSplit) -> None:
    assert [e.question_id for e in load_examples(toy_split, limit=3)] == [0, 1, 2]
    assert load_examples(toy_split, limit=0) == []
    with pytest.raises(ValueError):
        load_examples(toy_split, limit=-1)


def test_ids_keep_file_order_then_limit(toy_split: BirdSplit) -> None:
    got = load_examples(toy_split, ids=[9, 2, 5], limit=2)
    assert [e.question_id for e in got] == [2, 5]


def test_unknown_ids_raise(toy_split: BirdSplit) -> None:
    with pytest.raises(KeyError):
        load_examples(toy_split, ids=[0, 999])


def test_missing_data_has_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_bird"):
        load_examples("dev", data_dir=tmp_path)


def test_difficulty_counts(toy_split: BirdSplit) -> None:
    counts = difficulty_counts(load_examples(toy_split))
    assert counts == {"simple": 6, "moderate": 3, "challenging": 1}


def test_committed_subset_file_is_consistent() -> None:
    """The committed 100-question subset must be self-consistent (no data download needed)."""
    payload = json.loads(SUBSET_FILE.read_text(encoding="utf-8"))
    ids = load_id_file(SUBSET_FILE)
    assert len(ids) == len(set(ids)) == payload["n"] == 100
    assert ids == sorted(ids)
    assert sum(payload["subset_counts"].values()) == 100
    assert payload["subset_counts"] == {"simple": 60, "moderate": 30, "challenging": 10}
