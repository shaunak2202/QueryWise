"""Schema linking: choose the tables and columns a question needs.

Signals (each recorded as a *reason* per column, so misses can be diagnosed):

* ``embed``   top-k columns by cosine similarity between the question + evidence and a column's
              documentation (name, BIRD description, value description, sample values)
* ``name``    the column's name (or expanded name) appears verbatim in the question/evidence
* ``value``   a phrase from the question/evidence equals a stored value of the column
              (case-insensitive), e.g. "Directly Funded" -> schools.FundingType = 'Directly funded'
* ``key``     primary keys of kept tables, and foreign-key columns joining two kept tables

The linker is only ever given the question, evidence and database, never gold SQL.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bird_agent.dbdocs import ColumnDoc, load_column_docs
from bird_agent.embed import Embedder, cached_embed
from bird_agent.executor import connect_readonly, quote_ident

MAX_INDEXED_VALUES_PER_COLUMN = 50_000
MAX_VALUE_LEN = 60
MAX_COLUMNS_PER_VALUE = 4  # values found in more columns than this are too generic to be evidence
MAX_NGRAM = 6

_STOPWORDS = frozenset(
    re.findall(
        r"\w+",
        """a an the of in on at to for from by with and or not no is are was were be been what which
    who whom whose how many much list give show name names please among between than that this
    those these it its their there as do does did have has had per each all any top most least
    more less yes""",
    )
)


@dataclass
class LinkResult:
    columns: dict[str, list[str]] = field(default_factory=dict)  # "table.col" (lower) -> reasons
    tables: set[str] = field(default_factory=set)  # lower-cased
    matched_values: dict[str, list[str]] = field(default_factory=dict)  # col key -> values

    def add(self, key: str, reason: str) -> None:
        reasons = self.columns.setdefault(key, [])
        if reason not in reasons:
            reasons.append(reason)
        self.tables.add(key.split(".", 1)[0])


ValueIndex = dict[str, list[list[str]]]  # lower-cased value -> [[column key, stored value], ...]


def build_value_index(db_path: Path, docs: list[ColumnDoc]) -> ValueIndex:
    """Lower-cased stored text value -> the columns containing it, with the stored spelling."""
    index: dict[str, dict[str, str]] = {}
    with connect_readonly(db_path, lenient_text=True) as conn:
        for d in docs:
            col, tab = quote_ident(d.column), quote_ident(d.table)
            rows = conn.execute(
                f"SELECT DISTINCT {col} FROM {tab} WHERE typeof({col}) = 'text' "
                f"AND length({col}) BETWEEN 2 AND {MAX_VALUE_LEN} "
                f"LIMIT {MAX_INDEXED_VALUES_PER_COLUMN}"
            ).fetchall()
            for (v,) in rows:
                index.setdefault(" ".join(v.split()).lower(), {}).setdefault(d.key, v)
    return {k: [[col, v] for col, v in sorted(cols.items())] for k, cols in index.items()}


def load_value_index(db_path: Path, docs: list[ColumnDoc], cache_dir: Path) -> ValueIndex:
    cache = cache_dir / f"values_{db_path.stem}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    index = build_value_index(db_path, docs)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(index), encoding="utf-8")
    return index


def candidate_phrases(text: str) -> set[str]:
    """Quoted strings plus word n-grams (1..MAX_NGRAM) that are not pure stopwords/numbers."""
    phrases = {m.strip().lower() for m in re.findall(r"['\"`]([^'\"`]{2,60})['\"`]", text)}
    words = re.findall(r"[\w\-\.&/+']+", text)
    words = [w.strip(".'") for w in words]
    for n in range(1, MAX_NGRAM + 1):
        for i in range(len(words) - n + 1):
            gram = words[i : i + n]
            if n == 1 and (gram[0].lower() in _STOPWORDS or len(gram[0]) < 3):
                continue
            if all(w.lower() in _STOPWORDS or w.isdigit() for w in gram):
                continue
            phrases.add(" ".join(gram).lower())
    return {p for p in phrases if p}


def _mentions(text_lower: str, name: str) -> bool:
    name = name.strip().lower()
    if len(name) < 3:
        return False
    return re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", text_lower) is not None


class SchemaLinker:
    def __init__(
        self,
        embedder: Embedder,
        *,
        top_k: int = 20,
        use_values: bool = True,
        use_names: bool = True,
        cache_dir: Path = Path(".cache"),
    ) -> None:
        self.embedder = embedder
        self.top_k = top_k
        self.use_values = use_values
        self.use_names = use_names
        self.cache_dir = cache_dir
        self._db: dict[Path, tuple[list[ColumnDoc], np.ndarray, ValueIndex]] = {}
        self._query_vecs: dict[str, np.ndarray] = {}

    def _load(self, db_path: Path, description_dir: Path):
        if db_path not in self._db:
            docs = load_column_docs(db_path, description_dir, self.cache_dir)
            vecs = cached_embed(self.embedder, [d.text() for d in docs], self.cache_dir)
            values = load_value_index(db_path, docs, self.cache_dir) if self.use_values else {}
            self._db[db_path] = (docs, vecs, values)
        return self._db[db_path]

    def docs(self, db_path: Path, description_dir: Path) -> list[ColumnDoc]:
        return self._load(db_path, description_dir)[0]

    def link(
        self, question: str, evidence: str, db_path: Path, description_dir: Path
    ) -> LinkResult:
        docs, vecs, values = self._load(db_path, description_dir)
        text = f"{question}\n{evidence}".strip()
        result = LinkResult()

        if text not in self._query_vecs:
            self._query_vecs[text] = self.embedder.embed([text])[0]
        q = self._query_vecs[text]
        sims = vecs @ q
        for i in np.argsort(-sims)[: self.top_k]:
            result.add(docs[i].key, "embed")

        if self.use_names:
            low = text.lower()
            for d in docs:
                if _mentions(low, d.column) or (
                    d.expanded_name and _mentions(low, d.expanded_name)
                ):
                    result.add(d.key, "name")

        if self.use_values:
            # Single words must match the stored value's case exactly ("free" in "eligible free
            # rate" must not match a surname 'Free'); multi-word phrases match case-insensitively
            # ("Directly Funded" -> 'Directly funded').
            raw_words = {w.strip(".'") for w in re.findall(r"[\w\-\.&/+']+", text)}
            for phrase in candidate_phrases(text):
                hits = values.get(phrase)
                if hits and " " not in phrase:
                    hits = [h for h in hits if h[1] in raw_words or f"'{h[1]}'" in text]
                if hits and len(hits) <= MAX_COLUMNS_PER_VALUE:
                    for key, stored in hits:
                        result.add(key, "value")
                        seen = result.matched_values.setdefault(key, [])
                        if stored not in seen:
                            seen.append(stored)

        # Structural closure: keys of kept tables, and FK columns connecting kept tables.
        kept = set(result.tables)
        by_key = {d.key: d for d in docs}
        for d in docs:
            if d.table.lower() not in kept:
                continue
            if d.is_pk:
                result.add(d.key, "key")
            for target in d.fk_to:
                t_table, _, t_col = target.partition(".")
                if t_table.lower() in kept:
                    result.add(d.key, "key")
                    tkey = f"{t_table}.{t_col}".lower()
                    if tkey in by_key:
                        result.add(tkey, "key")
        # Undeclared join keys: many BIRD databases omit FOREIGN KEY constraints, so an id-like
        # column name shared by two kept tables (e.g. Patient.ID / Examination.ID) is kept too.
        pk_names = {d.column.lower() for d in docs if d.is_pk and d.table.lower() in kept}
        tables_by_col: dict[str, list[ColumnDoc]] = {}
        for d in docs:
            if d.table.lower() in kept:
                tables_by_col.setdefault(d.column.lower(), []).append(d)
        for name, cols in tables_by_col.items():
            if len(cols) > 1 and (name.endswith("id") or name in pk_names):
                for d in cols:
                    result.add(d.key, "key")
        return result
