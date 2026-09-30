"""Error analysis (Phase 5): LLM pre-labels each failure; a human spot-checks a sample.

Unlike the agent, the labeller *does* see gold SQL and gold results. That is fine here: labelling
happens after evaluation and never feeds back into predictions.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from bird_agent.data import BirdExample
from bird_agent.executor import execute_sql
from bird_agent.llm.base import LLM, Message

CATEGORIES: dict[str, str] = {
    "wrong_join": "joins the wrong tables, on the wrong keys, or with the wrong join type",
    "wrong_filter_or_value": (
        "WHERE/HAVING conditions wrong: wrong literal, casing, date/number format, wrong column "
        "filtered, or missing/extra condition"
    ),
    "wrong_aggregation": (
        "wrong aggregate/grouping/ordering/limit, wrong arithmetic (e.g. integer division, missing "
        "CAST), DISTINCT problems, or ratio/percentage computed differently"
    ),
    "schema_linking_miss": (
        "uses the wrong column or table because the right one was missing from the prompt or "
        "misidentified"
    ),
    "evidence_misread": "ignores or misapplies the provided external-knowledge (evidence) hint",
    "gold_ambiguous_or_wrong": (
        "the prediction is a reasonable reading of the question, but the gold SQL makes a "
        "different defensible choice (or is arguably wrong); includes differences only in returned "
        "columns or column order that the question does not pin down"
    ),
    "other": "anything else (e.g. execution error or timeout with no clear cause above)",
}

LABELLER_SYSTEM = (
    "You are an expert SQL reviewer doing error analysis for a text-to-SQL benchmark. A model's "
    "SQL was judged incorrect because its result set differs from the gold SQL's. Classify the "
    "PRIMARY reason into exactly one category. Be critical of the gold SQL too: benchmark gold "
    "queries are sometimes ambiguous or wrong. Reply with JSON only."
)


@dataclass
class ErrorCase:
    question_id: int
    db_id: str
    difficulty: str
    question: str
    evidence: str
    gold_sql: str
    pred_sql: str | None
    pred_error: str | None
    gold_rows_preview: str
    pred_rows_preview: str
    missed_columns: list[str]


@dataclass
class ErrorLabel:
    question_id: int
    category: str
    explanation: str
    raw: str


def _preview(db: Path, sql: str | None, n: int = 5) -> tuple[str, str | None]:
    if not sql:
        return "(no SQL)", None
    res = execute_sql(db, sql, timeout_s=30.0, max_rows=n, lenient_text=True)
    if not res.ok:
        return f"(error: {res.error})", res.error
    text = f"columns={res.columns} rows={res.rows!r}" + (" ..." if res.truncated else "")
    return (text if len(text) <= 800 else text[:797] + "..."), None


def build_case(ex: BirdExample, pred: dict, db_path: Path) -> ErrorCase:
    gold_preview, _ = _preview(db_path, ex.gold_sql)
    pred_preview, pred_err = _preview(db_path, pred.get("pred_sql"))
    missed = (pred.get("linking_eval") or {}).get("missed_columns", [])
    return ErrorCase(
        question_id=ex.question_id,
        db_id=ex.db_id,
        difficulty=ex.difficulty,
        question=ex.question,
        evidence=ex.evidence,
        gold_sql=ex.gold_sql,
        pred_sql=pred.get("pred_sql"),
        pred_error=pred_err or pred.get("error_trace"),
        gold_rows_preview=gold_preview,
        pred_rows_preview=pred_preview,
        missed_columns=missed,
    )


def labeller_messages(case: ErrorCase) -> list[Message]:
    cats = "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
    missed = ", ".join(case.missed_columns) if case.missed_columns else "(none)"
    user = f"""Categories:
{cats}

Question: {case.question}
External knowledge (evidence): {case.evidence or "(none)"}

Gold SQL:
```sql
{case.gold_sql}
```
Gold result (first rows): {case.gold_rows_preview}

Predicted SQL:
```sql
{case.pred_sql or "(none)"}
```
Predicted result (first rows): {case.pred_rows_preview}

Gold-SQL columns that were NOT shown to the model (schema-linking misses): {missed}

Reply with JSON: {{"category": "<one of the category keys>", "explanation": "<one or two \
sentences naming the specific difference>"}}"""
    return [{"role": "system", "content": LABELLER_SYSTEM}, {"role": "user", "content": user}]


def parse_label(question_id: int, text: str) -> ErrorLabel:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    category, explanation = "other", "unparseable labeller output"
    if match:
        try:
            obj = json.loads(match.group(0))
            category = str(obj.get("category", "other")).strip()
            explanation = str(obj.get("explanation", "")).strip()
        except json.JSONDecodeError:
            pass
    if category not in CATEGORIES:
        explanation = f"(labeller returned unknown category {category!r}) {explanation}"
        category = "other"
    return ErrorLabel(question_id, category, explanation, text)


def label_case(llm: LLM, case: ErrorCase) -> ErrorLabel:
    return parse_label(case.question_id, llm.complete(labeller_messages(case)).text)


def to_json(obj: ErrorCase | ErrorLabel) -> str:
    return json.dumps(asdict(obj))
