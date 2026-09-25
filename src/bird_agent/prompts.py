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


def zero_shot_messages(schema: str, question: str, evidence: str) -> list[Message]:
    user = ZERO_SHOT_TEMPLATE.format(
        schema=schema, evidence=evidence.strip() or "(none)", question=question.strip()
    )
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
