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
from bird_agent.executor import execute_sql
from bird_agent.llm.base import LLM, Completion
from bird_agent.prompts import extract_sql, zero_shot_messages
from bird_agent.schema import render_schema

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

    def to_dict(self) -> dict:
        return {
            "sql": self.sql,
            "wall_s": self.wall_s,
            "attempts": [asdict(a) for a in self.attempts],
        }


class Agent:
    def __init__(self, llm: LLM, cfg: AgentConfig, *, exec_timeout_s: float = 30.0) -> None:
        self.llm = llm
        self.cfg = cfg
        self.exec_timeout_s = exec_timeout_s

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
        schema = render_schema(db_path, sample_rows=self.cfg.sample_rows)
        completion = self.llm.complete(zero_shot_messages(schema, question, evidence))
        attempt = self._attempt(1, completion, db_path)
        return AgentResult(attempt.sql, [attempt], time.perf_counter() - start)
