"""The text-to-SQL agent.

The agent sees only the question, the evidence hint and the database. It is deliberately never
handed a ``BirdExample`` so gold SQL cannot leak into a prompt; scoring happens afterwards in
``run.py``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bird_agent.config import AgentConfig
from bird_agent.dbdocs import load_column_docs
from bird_agent.executor import execute_sql
from bird_agent.linker import LinkResult, SchemaLinker
from bird_agent.llm.base import LLM, Completion
from bird_agent.prompts import extract_sql, zero_shot_messages
from bird_agent.schema import render_annotated, render_schema

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"

# Rows fetched when the agent executes its own SQL (for the attempt log / feedback only).
AGENT_MAX_ROWS = 50


@dataclass
class Attempt:
    index: int
    sql: str
    raw_output: str
    exec_ok: bool
    exec_error: str | None
    exec_timed_out: bool
    n_rows: int | None
    exec_s: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    llm_latency_s: float
    rate_limit_wait_s: float
    finish_reason: str | None


@dataclass
class AgentResult:
    sql: str
    attempts: list[Attempt] = field(default_factory=list)
    wall_s: float = 0.0
    link: LinkResult | None = None

    def to_dict(self) -> dict:
        out: dict = {
            "sql": self.sql,
            "wall_s": self.wall_s,
            "attempts": [asdict(a) for a in self.attempts],
        }
        if self.link is not None:
            out["linked_tables"] = sorted(self.link.tables)
            out["linked_columns"] = self.link.columns
            out["matched_values"] = self.link.matched_values
        return out


class Agent:
    def __init__(
        self,
        llm: LLM,
        cfg: AgentConfig,
        *,
        exec_timeout_s: float = 30.0,
        linker: SchemaLinker | None = None,
        cache_dir: Path = CACHE_DIR,
    ) -> None:
        self.llm = llm
        self.cfg = cfg
        self.exec_timeout_s = exec_timeout_s
        self.cache_dir = cache_dir
        if linker is None and cfg.linking is not None:
            from bird_agent.embed import build_embedder

            linker = SchemaLinker(
                build_embedder(cfg.linking.embedder),
                top_k=cfg.linking.top_k,
                use_names=cfg.linking.use_names,
                use_values=cfg.linking.use_values,
                cache_dir=cache_dir,
            )
        self.linker = linker

    def build_schema(
        self, question: str, evidence: str, db_path: Path
    ) -> tuple[str, LinkResult | None]:
        """Schema text for the prompt, plus the linking decision (if linking is enabled)."""
        description_dir = db_path.parent / "database_description"
        link = (
            self.linker.link(question, evidence, db_path, description_dir) if self.linker else None
        )
        if self.cfg.schema_format == "ddl":
            if link is not None:
                raise ValueError("schema linking requires schema_format: annotated")
            return render_schema(db_path, sample_rows=self.cfg.sample_rows), None
        docs = load_column_docs(db_path, description_dir, self.cache_dir)
        schema = render_annotated(
            docs,
            keep=set(link.columns) if link else None,
            descriptions=self.cfg.descriptions,
            sample_values=self.cfg.sample_values,
            matched_values=link.matched_values if link else None,
        )
        return schema, link

    def _attempt(self, index: int, completion: Completion, db_path: Path) -> Attempt:
        sql = extract_sql(completion.text)
        res = execute_sql(
            db_path, sql, timeout_s=self.exec_timeout_s, max_rows=AGENT_MAX_ROWS, lenient_text=True
        )
        return Attempt(
            index=index,
            sql=sql,
            raw_output=completion.text,
            exec_ok=res.ok,
            exec_error=res.error,
            exec_timed_out=res.timed_out,
            n_rows=len(res.rows) if res.ok else None,
            exec_s=res.elapsed_s,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            reasoning_tokens=completion.reasoning_tokens,
            llm_latency_s=completion.latency_s,
            rate_limit_wait_s=completion.rate_limit_wait_s,
            finish_reason=completion.finish_reason,
        )

    def answer(self, question: str, evidence: str, db_path: Path) -> AgentResult:
        start = time.perf_counter()
        schema, link = self.build_schema(question, evidence, db_path)
        completion = self.llm.complete(zero_shot_messages(schema, question, evidence))
        attempt = self._attempt(1, completion, db_path)
        return AgentResult(attempt.sql, [attempt], time.perf_counter() - start, link)
