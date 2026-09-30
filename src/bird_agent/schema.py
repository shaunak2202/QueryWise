"""Render a database schema as text for prompts."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from bird_agent.dbdocs import ColumnDoc
from bird_agent.executor import connect_readonly, quote_ident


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


def _ident(name: str) -> str:
    """Bare identifier when safe, else backticks (the style BIRD's own SQL uses)."""
    if name.isidentifier() and name.isascii():
        return name
    return "`" + name.replace("`", "``") + "`"


def _column_comment(
    doc: ColumnDoc, *, descriptions: bool, sample_values: bool, matched: list[str]
) -> str:
    parts: list[str] = []
    if descriptions:
        if doc.expanded_name and doc.expanded_name.lower() != doc.column.lower():
            parts.append(doc.expanded_name)
        if doc.description and doc.description.lower() != doc.expanded_name.lower():
            parts.append(doc.description)
        if doc.value_description:
            vd = doc.value_description
            parts.append("values: " + (vd if len(vd) <= 200 else vd[:197] + "..."))
    if sample_values and doc.sample_values:
        parts.append("examples: " + ", ".join(repr(v) for v in doc.sample_values))
    if matched:
        parts.append("question mentions stored value(s): " + ", ".join(repr(v) for v in matched))
    return " | ".join(p.strip().rstrip(".") for p in parts if p.strip())


def render_annotated(
    docs: list[ColumnDoc],
    *,
    keep: set[str] | None = None,
    descriptions: bool = True,
    sample_values: bool = True,
    matched_values: dict[str, list[str]] | None = None,
) -> str:
    """CREATE TABLE statements synthesised from column docs, one comment per column.

    ``keep`` (lower-cased "table.column" keys) prunes columns; tables with no kept column are
    dropped. Foreign keys are shown only when both ends are kept.
    """
    matched_values = matched_values or {}
    tables: dict[str, list[ColumnDoc]] = {}
    for d in docs:
        if keep is None or d.key in keep:
            tables.setdefault(d.table, []).append(d)
    kept_keys = {d.key for cols in tables.values() for d in cols}

    out: list[str] = []
    for table, cols in tables.items():
        lines = []
        pks = [d for d in cols if d.is_pk]
        for d in cols:
            line = f"  {_ident(d.column)} {d.type}".rstrip()
            if len(pks) == 1 and d.is_pk:
                line += " PRIMARY KEY"
            comment = _column_comment(
                d,
                descriptions=descriptions,
                sample_values=sample_values,
                matched=matched_values.get(d.key, []),
            )
            lines.append((line, comment))
        constraints = []
        if len(pks) > 1:
            constraints.append(f"  PRIMARY KEY ({', '.join(_ident(d.column) for d in pks)})")
        for d in cols:
            for target in d.fk_to:
                t_table, _, t_col = target.partition(".")
                if f"{t_table}.{t_col}".lower() in kept_keys:
                    constraints.append(
                        f"  FOREIGN KEY ({_ident(d.column)}) "
                        f"REFERENCES {_ident(t_table)}({_ident(t_col)})"
                    )
        body = []
        n = len(lines) + len(constraints)
        for i, (line, comment) in enumerate(lines):
            sep = "," if i < n - 1 else ""
            body.append(f"{line}{sep}" + (f" -- {comment}" if comment else ""))
        body += [c + ("," if j < len(constraints) - 1 else "") for j, c in enumerate(constraints)]
        out.append(f"CREATE TABLE {_ident(table)} (\n" + "\n".join(body) + "\n);")
    return "\n\n".join(out)
