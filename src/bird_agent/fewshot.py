"""Few-shot example retrieval from the BIRD **train** split (Phase 4).

Rule: dev questions and gold SQL must never enter prompts or indexes. The index is built only from
``train.json``, and :class:`FewShotRetriever` refuses to build if any train example shares a
database or an identical question with the evaluation split.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bird_agent.data import DEFAULT_DATA_DIR
from bird_agent.embed import Embedder, cached_embed

DEFAULT_TRAIN_FILE = DEFAULT_DATA_DIR / "train" / "train.json"


@dataclass(frozen=True)
class TrainExample:
    db_id: str
    question: str
    evidence: str
    sql: str

    def query_text(self) -> str:
        return f"{self.question}\n{self.evidence}".strip()


class LeakageError(RuntimeError):
    """The retrieval index would contain evaluation-split data."""


def load_train(path: Path = DEFAULT_TRAIN_FILE) -> list[TrainExample]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_bird.py --split train-questions`."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        TrainExample(r["db_id"], r["question"].strip(), (r.get("evidence") or "").strip(), r["SQL"])
        for r in raw
    ]


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def leakage_check(
    train: list[TrainExample], eval_db_ids: set[str], eval_questions: set[str]
) -> dict:
    """Overlap between the train index and the *whole* evaluation split (databases, and
    case/space-normalised questions). ``passed`` is True only if both overlaps are empty."""
    db_overlap = sorted({ex.db_id for ex in train} & eval_db_ids)
    eval_norm = {_norm(q) for q in eval_questions}
    question_overlap = sum(_norm(ex.question) in eval_norm for ex in train)
    return {
        "n_train": len(train),
        "n_train_dbs": len({ex.db_id for ex in train}),
        "n_eval_dbs": len(eval_db_ids),
        "n_eval_questions": len(eval_questions),
        "db_overlap": db_overlap,
        "question_overlap": question_overlap,
        "passed": not db_overlap and not question_overlap,
    }


class FewShotRetriever:
    def __init__(
        self,
        embedder: Embedder,
        train: list[TrainExample],
        *,
        eval_db_ids: set[str],
        eval_questions: set[str],
        cache_dir: Path,
    ) -> None:
        self.leakage = leakage_check(train, eval_db_ids, eval_questions)
        if self.leakage["db_overlap"]:
            raise LeakageError(
                f"train examples use evaluation databases: {self.leakage['db_overlap']}"
            )
        if self.leakage["question_overlap"]:
            raise LeakageError(
                f"{self.leakage['question_overlap']} train questions also appear in the eval split"
            )

        # Drop exact duplicate questions so the k examples aren't copies of one another.
        seen: set[str] = set()
        self.examples: list[TrainExample] = []
        for ex in train:
            key = _norm(ex.question)
            if key not in seen:
                seen.add(key)
                self.examples.append(ex)
        self.embedder = embedder
        self.vectors = cached_embed(embedder, [ex.query_text() for ex in self.examples], cache_dir)

    def retrieve(self, question: str, evidence: str, k: int) -> list[TrainExample]:
        q = self.embedder.embed([f"{question}\n{evidence}".strip()])[0]
        order = np.argsort(-(self.vectors @ q))[:k]
        return [self.examples[i] for i in order]


def format_examples(examples: list[TrainExample]) -> str:
    blocks = []
    for i, ex in enumerate(examples, 1):
        ev = ex.evidence or "(none)"
        blocks.append(
            f"Example {i} (database: {ex.db_id})\n-- External knowledge: {ev}\n"
            f"-- Question: {ex.question}\n```sql\n{ex.sql.strip()}\n```"
        )
    return (
        "Worked examples from OTHER databases. Their tables are NOT in this database; use them "
        "only for SQL patterns (joins, aggregation, how external knowledge maps to SQL).\n\n"
        + "\n\n".join(blocks)
    )
