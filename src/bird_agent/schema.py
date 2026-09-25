"""Render a database schema as text for prompts."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from bird_agent.executor import connect_readonly


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@lru_cache(maxsize=64)
def table_ddls(db_path: Path) -> tuple[tuple[str, str], ...]:
    """(table name, original CREATE TABLE statement) for every user table, in file order."""
    with connect_readonly(db_path) as conn:
        rows = conn.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type = 'table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
    return tuple((name, sql.strip()) for name, sql in rows)


def sample_rows_comment(db_path: Path, table: str, n: int) -> str:
    """``/* n example rows */`` block in the style of common text-to-SQL prompts."""
    with connect_readonly(db_path, lenient_text=True) as conn:
        cur = conn.execute(f"SELECT * FROM {quote_ident(table)} LIMIT {int(n)}")
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()

    def fmt(v: object) -> str:
        s = repr(v) if not isinstance(v, str) else v
        return s if len(s) <= 40 else s[:37] + "..."

    lines = ["\t".join(cols), *("\t".join(fmt(v) for v in r) for r in rows)]
    return f"/*\n{len(rows)} example rows from {table}:\n" + "\n".join(lines) + "\n*/"


def render_schema(db_path: Path, *, sample_rows: int = 0, tables: set[str] | None = None) -> str:
    """Full DDL (optionally restricted to ``tables``), each followed by optional sample rows."""
    parts: list[str] = []
    for name, ddl in table_ddls(db_path):
        if tables is not None and name not in tables:
            continue
        parts.append(ddl)
        if sample_rows > 0:
            parts.append(sample_rows_comment(db_path, name, sample_rows))
    return "\n\n".join(parts)
