"""Loading BIRD examples and locating their SQLite databases.

Layout expected under ``data_dir`` (what ``scripts/download_bird.py`` produces)::

    <data_dir>/dev_20240627/dev.json
    <data_dir>/dev_20240627/dev_databases/<db_id>/<db_id>.sqlite
    <data_dir>/dev_20240627/dev_databases/<db_id>/database_description/<table>.csv

Run ``python -m bird_agent.data --limit 5`` to sanity-check a local copy.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Difficulty = Literal["simple", "moderate", "challenging"]
DIFFICULTIES: tuple[Difficulty, ...] = ("simple", "moderate", "challenging")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "bird"

# Split name -> (directory, questions file, databases directory).
SPLITS: dict[str, tuple[str, str, str]] = {
    "dev": ("dev_20240627", "dev.json", "dev_databases"),
}


@dataclass(frozen=True)
class BirdExample:
    question_id: int
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: Difficulty


@dataclass(frozen=True)
class BirdSplit:
    """Paths for one BIRD split on disk."""

    name: str
    root: Path
    questions_file: Path
    databases_dir: Path

    @classmethod
    def locate(cls, split: str = "dev", data_dir: Path | None = None) -> BirdSplit:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLITS)}")
        dirname, questions, dbs = SPLITS[split]
        root = (data_dir or DEFAULT_DATA_DIR) / dirname
        return cls(split, root, root / questions, root / dbs)

    def db_path(self, db_id: str) -> Path:
        return self.databases_dir / db_id / f"{db_id}.sqlite"

    def description_dir(self, db_id: str) -> Path:
        return self.databases_dir / db_id / "database_description"


def _parse(raw: dict) -> BirdExample:
    difficulty = raw["difficulty"]
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Unexpected difficulty {difficulty!r} for question {raw['question_id']}")
    return BirdExample(
        question_id=int(raw["question_id"]),
        db_id=raw["db_id"],
        question=raw["question"],
        evidence=raw.get("evidence") or "",
        gold_sql=raw["SQL"],
        difficulty=difficulty,
    )


def load_examples(
    split: str | BirdSplit = "dev",
    *,
    data_dir: Path | None = None,
    ids: Iterable[int] | None = None,
    limit: int | None = None,
) -> list[BirdExample]:
    """Load examples in file order, optionally restricted to ``ids`` and truncated to ``limit``.

    ``ids`` filters but keeps the dataset's original order, so results are deterministic
    regardless of how the id file is ordered. ``limit`` is applied after ``ids``.
    """
    bird = split if isinstance(split, BirdSplit) else BirdSplit.locate(split, data_dir)
    if not bird.questions_file.exists():
        raise FileNotFoundError(
            f"{bird.questions_file} not found. Run `python scripts/download_bird.py` first."
        )
    with bird.questions_file.open(encoding="utf-8") as f:
        examples = [_parse(raw) for raw in json.load(f)]

    if ids is not None:
        wanted = set(ids)
        examples = [ex for ex in examples if ex.question_id in wanted]
        missing = wanted - {ex.question_id for ex in examples}
        if missing:
            raise KeyError(f"{len(missing)} requested ids not in split: {sorted(missing)[:10]}")
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        examples = examples[:limit]
    return examples


def load_id_file(path: Path) -> list[int]:
    """Read a subset file written by ``scripts/make_subset.py``."""
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    return [int(i) for i in payload["question_ids"]]


def difficulty_counts(examples: Sequence[BirdExample]) -> dict[str, int]:
    counts = Counter(ex.difficulty for ex in examples)
    return {d: counts.get(d, 0) for d in DIFFICULTIES}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect a local BIRD split.")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--subset", type=Path, default=None, help="JSON id file")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    bird = BirdSplit.locate(args.split, args.data_dir)
    ids = load_id_file(args.subset) if args.subset else None
    examples = load_examples(bird, ids=ids, limit=args.limit)
    missing_dbs = sorted({ex.db_id for ex in examples if not bird.db_path(ex.db_id).exists()})

    print(f"split={bird.name} examples={len(examples)} dbs={len({e.db_id for e in examples})}")
    print(f"difficulty={difficulty_counts(examples)}")
    if missing_dbs:
        print(f"MISSING databases: {missing_dbs}")
    for ex in examples[:3]:
        print(f"- [{ex.question_id}] ({ex.difficulty}, {ex.db_id}) {ex.question}")


if __name__ == "__main__":
    main()
