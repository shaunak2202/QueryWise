"""Per-column documentation for a BIRD database: types, keys, descriptions, sample values.

Sources: ``PRAGMA table_info`` / ``foreign_key_list`` from the SQLite file, plus BIRD's
``database_description/<table>.csv`` files. The CSVs are mostly UTF-8 (with BOM) but a few are
cp1252, and their column names don't always match the database's case or whitespace, so matching
is case-insensitive on stripped names.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bird_agent.executor import connect_readonly
from bird_agent.schema import quote_ident

SAMPLE_VALUES = 3
MAX_VALUE_CHARS = 60


@dataclass
class ColumnDoc:
    table: str
    column: str
    type: str
    is_pk: bool = False
    fk_to: list[str] = field(default_factory=list)  # ["other_table.other_col", ...]
    expanded_name: str = ""
    description: str = ""
    value_description: str = ""
    sample_values: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.table}.{self.column}".lower()

    def text(self) -> str:
        """Natural-language rendering used for embedding retrieval."""
        parts = [f"{self.table}.{self.column}"]
        if self.expanded_name and self.expanded_name.lower() != self.column.lower():
            parts.append(self.expanded_name)
        if self.description:
            parts.append(self.description)
        if self.value_description:
            parts.append(self.value_description[:300])
        if self.sample_values:
            parts.append("examples: " + ", ".join(self.sample_values))
        return " | ".join(parts)


def _read_csv(path: Path) -> list[dict[str, str]]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        rows.append({(k or "").strip(): " ".join((v or "").split()) for k, v in row.items()})
    return rows


def _norm(s: str) -> str:
    return " ".join(s.split()).lower()


def _clip(v: object) -> str:
    s = str(v)
    return s if len(s) <= MAX_VALUE_CHARS else s[: MAX_VALUE_CHARS - 3] + "..."


def build_column_docs(db_path: Path, description_dir: Path) -> list[ColumnDoc]:
    docs: list[ColumnDoc] = []
    with connect_readonly(db_path, lenient_text=True) as conn:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            )
        ]
        for table in tables:
            desc_rows: dict[str, dict[str, str]] = {}
            csv_path = next(
                (p for p in description_dir.glob("*.csv") if p.stem.lower() == table.lower()), None
            )
            if csv_path is not None:
                for row in _read_csv(csv_path):
                    desc_rows[_norm(row.get("original_column_name", ""))] = row

            fks: dict[str, list[str]] = {}
            for fk in conn.execute(f"PRAGMA foreign_key_list({quote_ident(table)})"):
                # (id, seq, table, from, to, on_update, on_delete, match)
                target = f"{fk[2]}.{fk[4]}" if fk[4] else fk[2]
                fks.setdefault(fk[3].lower(), []).append(target)

            for _, name, ctype, _, _, pk in conn.execute(
                f"PRAGMA table_info({quote_ident(table)})"
            ).fetchall():
                row = desc_rows.get(_norm(name), {})
                samples = conn.execute(
                    f"SELECT {quote_ident(name)} FROM {quote_ident(table)} "
                    f"WHERE {quote_ident(name)} IS NOT NULL AND {quote_ident(name)} != '' "
                    f"GROUP BY 1 ORDER BY count(*) DESC LIMIT {SAMPLE_VALUES}"
                ).fetchall()
                docs.append(
                    ColumnDoc(
                        table=table,
                        column=name,
                        type=ctype or "",
                        is_pk=bool(pk),
                        fk_to=fks.get(name.lower(), []),
                        expanded_name=row.get("column_name", ""),
                        description=row.get("column_description", ""),
                        value_description=row.get("value_description", ""),
                        sample_values=[_clip(s[0]) for s in samples],
                    )
                )
    return docs


def load_column_docs(db_path: Path, description_dir: Path, cache_dir: Path) -> list[ColumnDoc]:
    """``build_column_docs`` with a JSON cache (sampling values scans every column once)."""
    cache = cache_dir / f"coldocs_{db_path.stem}.json"
    if cache.exists():
        return [ColumnDoc(**d) for d in json.loads(cache.read_text(encoding="utf-8"))]
    docs = build_column_docs(db_path, description_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([asdict(d) for d in docs]), encoding="utf-8")
    return docs
