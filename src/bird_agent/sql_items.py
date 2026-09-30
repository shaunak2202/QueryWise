"""Which tables and columns does a SQL query reference? (Used to score schema-linking recall.)

Parsing uses sqlglot's SQLite dialect and scope analysis, so table aliases (``T1``, ``T2``) and
subqueries resolve to real tables. Unqualified columns are attributed to whichever table in scope
has a column of that name. Names are compared lower-cased, as SQLite does. Identifiers that don't
exist in the schema are dropped. BIRD gold SQL sometimes writes string literals in double quotes,
which sqlglot reads as identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

Schema = dict[str, set[str]]  # lower-cased table -> lower-cased columns


@dataclass
class SqlItems:
    tables: set[str] = field(default_factory=set)
    columns: set[str] = field(default_factory=set)  # "table.column", lower-cased
    parsed: bool = True  # False when we fell back to name matching


def _resolve_unqualified(name: str, candidates: set[str], schema: Schema) -> set[str]:
    return {f"{t}.{name}" for t in candidates if name in schema.get(t, set())}


def sql_items(sql: str, schema: Schema) -> SqlItems:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        mapping = {t: {c: "TEXT" for c in cols} for t, cols in schema.items()}
        tree = qualify(
            tree,
            schema=mapping,
            dialect="sqlite",
            validate_qualify_columns=False,
            identify=False,
        )
        items = SqlItems()
        for scope in traverse_scope(tree):
            real = {
                alias: src.name.lower()
                for alias, src in scope.sources.items()
                if isinstance(src, exp.Table) and src.name.lower() in schema
            }
            items.tables.update(real.values())
            for col in scope.columns:
                name = col.name.lower()
                if col.table:
                    table = real.get(col.table)
                    if table and name in schema[table]:
                        items.columns.add(f"{table}.{name}")
                else:
                    items.columns |= _resolve_unqualified(name, set(real.values()), schema)
        return items
    except (sqlglot.errors.SqlglotError, KeyError, ValueError, AttributeError):
        return _fallback(sql, schema)


def _fallback(sql: str, schema: Schema) -> SqlItems:
    items = SqlItems(parsed=False)
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return items
    items.tables = {t.name.lower() for t in tree.find_all(exp.Table) if t.name.lower() in schema}
    for col in tree.find_all(exp.Column):
        items.columns |= _resolve_unqualified(col.name.lower(), items.tables, schema)
    return items
