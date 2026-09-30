"""Prompt templates and SQL extraction from model output."""

from __future__ import annotations

import re

from bird_agent.llm.base import Message

SYSTEM_PROMPT = (
    "You are an expert data analyst who writes correct SQLite queries. "
    "Answer with exactly one SQLite SELECT statement inside a ```sql code block and nothing else."
)

# Modelled on the BIRD baseline prompt (DAMO-ConvAI bird/llm): schema, then evidence, then question.
ZERO_SHOT_TEMPLATE = """\
Database schema:
{schema}

-- External knowledge: {evidence}
-- Using valid SQLite and understanding the external knowledge, write a SQL query that answers the \
question below for the tables provided above.
-- Return only the columns the question asks for.
-- Question: {question}"""


def zero_shot_messages(
    schema: str, question: str, evidence: str, *, examples: str | None = None
) -> list[Message]:
    """The generation prompt. ``examples`` (few-shot block from the train split) is prepended;
    without it the prompt is byte-identical to the zero-shot baseline's."""
    user = ZERO_SHOT_TEMPLATE.format(
        schema=schema, evidence=evidence.strip() or "(none)", question=question.strip()
    )
    if examples:
        user = f"{examples}\n\n{user}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_FENCE = re.compile(r"```(?:sql|sqlite)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str:
    """Pull the SQL out of a model reply.

    Prefers the last fenced code block; otherwise uses the text from the first SELECT/WITH. Trailing
    semicolons are removed because ``sqlite3.execute`` accepts exactly one statement.
    """
    blocks = [b.strip() for b in _FENCE.findall(text) if b.strip()]
    if blocks:
        sql = blocks[-1]
    else:
        m = re.search(r"\b(WITH|SELECT)\b", text, re.IGNORECASE)
        sql = text[m.start() :] if m else text
    return sql.strip().rstrip(";").strip()


FEEDBACK_SUFFIX = (
    "Answer with exactly one corrected SQLite SELECT statement in a ```sql code block. If you are "
    "confident the previous query is already correct, repeat it unchanged."
)


def correction_feedback(
    trigger: str, sql: str, *, error: str | None, rows_preview: str, timeout_s: float
) -> str:
    """Feedback shown to the model after an attempt tripped a self-correction trigger.

    Uses only what the agent can observe by executing its own SQL; never gold SQL or results.
    """
    head = f"I executed your query:\n```sql\n{sql}\n```\n"
    if trigger == "error":
        body = f"It failed with this error:\n{error}\n"
    elif trigger == "timeout":
        body = (
            f"It did not finish within {timeout_s:g} seconds. Rewrite it so it runs efficiently "
            "(avoid unnecessary cross joins, correlated subqueries and repeated scans).\n"
        )
    elif trigger == "empty":
        body = (
            "It ran but returned no rows. Check that filter values match how the data is stored "
            "(spelling, capitalisation, date and number formats; see the example values in the "
            "schema), and that joins and conditions are not too restrictive.\n"
        )
    elif trigger == "all_null":
        body = (
            f"It returned only NULL values: {rows_preview}\n"
            "This often means an aggregate over no matching rows, the wrong column, or a filter or "
            "join that matches nothing.\n"
        )
    else:
        raise ValueError(f"unknown trigger {trigger!r}")
    return head + body + FEEDBACK_SUFFIX
