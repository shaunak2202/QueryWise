"""Error analysis (Phase 5): LLM pre-labels each failure; a reviewer spot-checks a sample.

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
    # Measured usage of the labelling call (absent on labels written before usage was recorded).
    prompt_tokens: int = 0
    completion_tokens: int = 0  # includes reasoning tokens
    reasoning_tokens: int = 0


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
    completion = llm.complete(labeller_messages(case))
    label = parse_label(case.question_id, completion.text)
    label.prompt_tokens = completion.prompt_tokens
    label.completion_tokens = completion.completion_tokens
    label.reasoning_tokens = completion.reasoning_tokens
    return label


def call_cost(
    prompt_tokens: int, completion_tokens: int, price_in: float, price_out: float
) -> float:
    """USD for one call, priced exactly as run metrics price it (per million tokens)."""
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1e6


def prompt_chars(case: ErrorCase) -> int:
    return sum(len(m["content"]) for m in labeller_messages(case))


def cost_summary(
    labels: list[dict],
    cases: dict[int, ErrorCase],
    *,
    price_in: float,
    price_out: float,
    calibration: dict | None = None,
) -> dict:
    """Token usage and cost of labelling a run.

    Labels that recorded usage are summed as ``measured``. Labels written before usage was
    recorded are reported separately as ``estimated``, and only when a ``calibration`` (measured
    tokens per prompt character and completion tokens per call, from re-sending a sample of the
    same cases to the same model) is available; the two are never merged into one number.
    """
    measured = [r for r in labels if "prompt_tokens" in r]
    unmeasured = [r for r in labels if "prompt_tokens" not in r]
    pt = sum(r["prompt_tokens"] for r in measured)
    ct = sum(r["completion_tokens"] for r in measured)
    out: dict = {
        "price_input_per_mtok": price_in,
        "price_output_per_mtok": price_out,
        "measured": {
            "n_calls": len(measured),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_tokens": sum(r["reasoning_tokens"] for r in measured),
            "cost_usd": call_cost(pt, ct, price_in, price_out),
        },
        "estimated": None,
    }
    if unmeasured:
        est: dict = {"n_calls": len(unmeasured), "is_estimate": True}
        if calibration is None:
            est["note"] = "no usage recorded; run `error_analysis.py calibrate-cost` to estimate"
        else:
            e_pt = round(
                calibration["prompt_tokens_per_char"]
                * sum(prompt_chars(cases[r["question_id"]]) for r in unmeasured)
            )
            e_ct = round(calibration["completion_tokens_per_call_mean"] * len(unmeasured))
            est |= {
                "prompt_tokens": e_pt,
                "completion_tokens": e_ct,
                "cost_usd": call_cost(e_pt, e_ct, price_in, price_out),
                "method": calibration["method"],
                "calibration": calibration,
            }
        out["estimated"] = est
    return out


def to_json(obj: ErrorCase | ErrorLabel) -> str:
    return json.dumps(asdict(obj))


def review_adjusted_shares(
    llm_counts: dict[str, int], reviewed: list[tuple[str, str]]
) -> dict[str, float | None]:
    """Estimated share of *all* failures in each category, according to the reviewer.

    The spot-check sample is stratified by LLM label (small categories are over-sampled), so raw
    reviewer counts are biased. Instead: share(c) = sum over LLM categories k of
    P(LLM = k) * P(reviewer = c | LLM = k), with P(reviewer | LLM) estimated from the reviewed
    rows (``reviewed`` = [(llm_label, review_label), ...]). LLM categories with failures but no
    reviewed row make the estimate undefined (None for every category).
    """
    total = sum(llm_counts.values())
    by_llm: dict[str, list[str]] = {}
    for llm, review in reviewed:
        by_llm.setdefault(llm, []).append(review)
    if total == 0 or any(n and k not in by_llm for k, n in llm_counts.items()):
        return {c: None for c in CATEGORIES}
    shares = dict.fromkeys(CATEGORIES, 0.0)
    for k, n in llm_counts.items():
        if not n:
            continue
        reviews = by_llm[k]
        for c in reviews:
            shares[c] += (n / total) / len(reviews)
    return shares


CATEGORIES_LIST = list(CATEGORIES)


def review_adjusted_ci95(
    llm_counts: dict[str, int],
    reviewed: list[tuple[str, str]],
    *,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, list[float] | None]:
    """Percentile bootstrap CI of ``review_adjusted_shares``: reviewed rows are resampled within
    each LLM-label stratum (the sampling design), LLM counts held fixed."""
    import random

    by_llm: dict[str, list[tuple[str, str]]] = {}
    for pair in reviewed:
        by_llm.setdefault(pair[0], []).append(pair)
    if review_adjusted_shares(llm_counts, reviewed)[CATEGORIES_LIST[0]] is None:
        return {c: None for c in CATEGORIES}
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {c: [] for c in CATEGORIES}
    for _ in range(resamples):
        sample = [rng.choice(rows) for rows in by_llm.values() for _ in rows]
        for c, v in review_adjusted_shares(llm_counts, sample).items():
            draws[c].append(v)
    out: dict[str, list[float] | None] = {}
    for c, vals in draws.items():
        vals.sort()
        out[c] = [vals[int(0.025 * (resamples - 1))], vals[int(0.975 * (resamples - 1))]]
    return out
