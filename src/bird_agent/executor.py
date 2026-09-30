"""Safe execution of model-generated SQL against BIRD's SQLite databases.

* Databases are opened read-only (``mode=ro`` URI), so generated SQL can never modify them.
* Timeouts use SQLite's progress handler: the query is aborted from inside the SQLite VM once the
  deadline passes. No threads or processes are killed, so the connection stays usable.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Row = tuple[Any, ...]

# How often (in SQLite VM instructions) the progress handler checks the clock.
_PROGRESS_STEPS = 10_000


@dataclass
class ExecResult:
    ok: bool
    rows: list[Row] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error: str | None = None
    timed_out: bool = False
    elapsed_s: float = 0.0
    truncated: bool = False

    @property
    def error_kind(self) -> str | None:
        if self.ok:
            return None
        return "timeout" if self.timed_out else "error"


def quote_ident(name: str) -> str:
    """Double-quote an SQLite identifier."""
    return '"' + name.replace('"', '""') + '"'


def connect_readonly(db_path: Path, *, lenient_text: bool = False) -> sqlite3.Connection:
    """Open ``db_path`` read-only.

    ``lenient_text`` decodes invalid UTF-8 with replacement characters instead of raising. It must
    stay off when scoring: the official evaluator uses sqlite3's default (strict) decoding, and a
    decode error there counts the query as incorrect.
    """
    if not db_path.exists():
        raise FileNotFoundError(db_path)
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True, check_same_thread=False)
    if lenient_text:
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


def execute_sql(
    db_path: Path,
    sql: str,
    *,
    timeout_s: float = 30.0,
    max_rows: int | None = None,
    lenient_text: bool = False,
) -> ExecResult:
    """Run ``sql`` and fetch its rows (all of them, or at most ``max_rows``).

    Never raises for SQL problems: errors and timeouts are reported in the result.
    """
    start = time.perf_counter()
    deadline = start + timeout_s
    timed_out = False

    def _check_deadline() -> int:
        nonlocal timed_out
        if time.perf_counter() > deadline:
            timed_out = True
            return 1  # non-zero aborts the running statement
        return 0

    try:
        conn = connect_readonly(db_path, lenient_text=lenient_text)
    except (FileNotFoundError, sqlite3.Error) as exc:
        return ExecResult(ok=False, error=f"{type(exc).__name__}: {exc}")

    try:
        conn.set_progress_handler(_check_deadline, _PROGRESS_STEPS)
        cur = conn.execute(sql)
        columns = [d[0] for d in cur.description or []]
        if max_rows is None:
            rows = cur.fetchall()
            truncated = False
        else:
            rows = cur.fetchmany(max_rows + 1)
            truncated = len(rows) > max_rows
            rows = rows[:max_rows]
        elapsed = time.perf_counter() - start
        return ExecResult(True, rows, columns, elapsed_s=elapsed, truncated=truncated)
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as exc:
        elapsed = time.perf_counter() - start
        if timed_out:
            return ExecResult(
                ok=False,
                error=f"Query exceeded the {timeout_s:g}s timeout",
                timed_out=True,
                elapsed_s=elapsed,
            )
        return ExecResult(ok=False, error=f"{type(exc).__name__}: {exc}", elapsed_s=elapsed)
    finally:
        conn.close()
