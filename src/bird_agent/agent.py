"""The text-to-SQL agent.

The agent sees only the question, the evidence hint and the database. It is deliberately never
handed a ``BirdExample`` so gold SQL cannot leak into a prompt; scoring happens afterwards in
``run.py``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bird_agent.config import AgentConfig, CorrectionConfig
from bird_agent.dbdocs import load_column_docs
from bird_agent.executor import ExecResult, execute_sql
from bird_agent.fewshot import FewShotRetriever, format_examples
from bird_agent.linker import LinkResult, SchemaLinker
from bird_agent.llm.base import LLM, Completion, Message
from bird_agent.prompts import correction_feedback, extract_sql, zero_shot_messages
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
    # Why this attempt would be (or was) retried: "error", "timeout", "empty", "all_null" or None.
    trigger: str | None = None
    rows_preview: str = ""


def detect_trigger(res: ExecResult, cfg: CorrectionConfig) -> str | None:
    """Self-correction trigger from the agent's own execution of its SQL (no gold involved)."""
    if not res.ok:
        if res.timed_out:
            return "timeout" if cfg.retry_on_error else None
        return "error" if cfg.retry_on_error else None
    if not res.rows:
        return "empty" if cfg.retry_on_empty else None
    if cfg.retry_on_all_null and all(v is None for row in res.rows for v in row):
        return "all_null"
    return None


def _preview(rows: list[tuple], n: int = 5) -> str:
    text = repr(rows[:n])
    return text if len(text) <= 300 else text[:297] + "..."


@dataclass
class AgentResult:
    sql: str
    attempts: list[Attempt] = field(default_factory=list)
    wall_s: float = 0.0
    link: LinkResult | None = None
    final_attempt: int = 1  # 1-based index of the attempt whose SQL is submitted
    fewshot_examples: list[str] = field(default_factory=list)  # "train_db: question", for audit

    def to_dict(self) -> dict:
        out: dict = {
            "sql": self.sql,
            "wall_s": self.wall_s,
            "attempts": [asdict(a) for a in self.attempts],
            "final_attempt": self.final_attempt,
        }
        if self.fewshot_examples:
            out["fewshot_examples"] = self.fewshot_examples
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
        fewshot: FewShotRetriever | None = None,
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
        if cfg.fewshot is not None and fewshot is None:
            raise ValueError("cfg.fewshot is set: pass a FewShotRetriever (built by run.py)")
        self.fewshot = fewshot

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
        # Triggers are always logged (with default settings when correction is off) so that
        # single-attempt runs also show how often they return errors or empty results.
        trigger = detect_trigger(res, self.cfg.correction or CorrectionConfig())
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
            trigger=trigger,
            rows_preview=_preview(res.rows) if res.ok else "",
        )

    def answer(self, question: str, evidence: str, db_path: Path) -> AgentResult:
        start = time.perf_counter()
        schema, link = self.build_schema(question, evidence, db_path)
        shots = (
            self.fewshot.retrieve(question, evidence, self.cfg.fewshot.k)
            if self.fewshot and self.cfg.fewshot
            else []
        )
        messages: list[Message] = zero_shot_messages(
            schema, question, evidence, examples=format_examples(shots) if shots else None
        )
        max_attempts = self.cfg.correction.max_attempts if self.cfg.correction else 1

        attempts: list[Attempt] = []
        while True:
            completion = self.llm.complete(messages)
            attempt = self._attempt(len(attempts) + 1, completion, db_path)
            attempts.append(attempt)
            if attempt.trigger is None or len(attempts) >= max_attempts:
                break
            if len(attempts) > 1 and attempt.sql == attempts[-2].sql:
                break  # the model kept its query after feedback; retrying again won't change it
            messages = [
                *messages,
                {"role": "assistant", "content": completion.text},
                {
                    "role": "user",
                    "content": correction_feedback(
                        attempt.trigger,
                        attempt.sql,
                        error=attempt.exec_error,
                        rows_preview=attempt.rows_preview,
                        timeout_s=self.exec_timeout_s,
                    ),
                },
            ]

        final = select_final(attempts)
        return AgentResult(
            final.sql,
            attempts,
            time.perf_counter() - start,
            link,
            final.index,
            [f"{ex.db_id}: {ex.question}" for ex in shots],
        )


def select_final(attempts: list[Attempt]) -> Attempt:
    """The answer to submit: the last attempt with no trigger; otherwise the last one that at
    least executed (an empty result beats an error); otherwise the last attempt."""
    for a in reversed(attempts):
        if a.trigger is None:
            return a
    for a in reversed(attempts):
        if a.exec_ok:
            return a
    return attempts[-1]
