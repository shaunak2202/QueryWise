"""Run one experiment end to end.

    python -m bird_agent.run --config configs/baseline.yaml [--limit N] [--subset FILE]

Writes ``results/<run_name>/``:

* ``config.yaml``        the fully resolved config (CLI overrides included)
* ``env.json``           model, library versions, git commit + dirty flag, one entry per session
* ``predictions.jsonl``  one line per question, appended and flushed as each finishes
* ``metrics.json``       recomputed from predictions.jsonl at the end of every session

Resumable: re-running the same command skips question ids already in ``predictions.jsonl``. If the
provider's quota runs out (:class:`RateLimitExhausted`), the run stops cleanly with exit code 3 and
can be resumed later with the identical command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sqlite3
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from bird_agent.agent import CACHE_DIR, Agent, AgentResult
from bird_agent.config import RunConfig
from bird_agent.data import PROJECT_ROOT, BirdExample, BirdSplit, load_examples, load_id_file
from bird_agent.dbdocs import load_column_docs
from bird_agent.fewshot import DEFAULT_TRAIN_FILE, FewShotRetriever, load_train
from bird_agent.llm import LLM, LLMError, RateLimitExhausted, build_llm
from bird_agent.metrics import compute_metrics, read_predictions
from bird_agent.scorer import score_prediction
from bird_agent.sql_items import sql_items

RESULTS_DIR = PROJECT_ROOT / "results"
EXIT_RATE_LIMITED = 3
_TRACKED_PACKAGES = ("bird-agent", "httpx", "numpy", "pydantic", "pyyaml", "python-dotenv")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state() -> dict[str, Any]:
    """Commit and dirty flag of the *code*. Outputs under results/ don't count: a run in progress
    appends to tracked prediction files, which must not mark concurrent runs as dirty."""
    status = _git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
    }


def environment_info(cfg: RunConfig) -> dict[str, Any]:
    versions = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "backend": cfg.llm.backend,
        "model": cfg.llm.model,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "sqlite": sqlite3.sqlite_version,
        "packages": versions,
        **git_state(),
    }


def _write_env(run_dir: Path, session: dict[str, Any]) -> None:
    path = run_dir / "env.json"
    sessions = json.loads(path.read_text())["sessions"] if path.exists() else []
    sessions.append(session)
    commits = {s["git_commit"] for s in sessions}
    models = {s["model"] for s in sessions}
    env = {
        **sessions[0],
        "sessions": sessions,
        # False if the run was resumed across code/model changes or ever ran on a dirty tree.
        "consistent": len(commits) == 1
        and len(models) == 1
        and not any(s["git_dirty"] for s in sessions),
    }
    path.write_text(json.dumps(env, indent=2) + "\n")


def resolve_examples(cfg: RunConfig) -> tuple[BirdSplit, list[BirdExample]]:
    split = BirdSplit.locate(cfg.data.split, cfg.data.data_dir)
    ids = load_id_file(PROJECT_ROOT / cfg.data.subset) if cfg.data.subset else None
    return split, load_examples(split, ids=ids, limit=cfg.data.limit)


def recompute_metrics(run_dir: Path) -> dict[str, Any]:
    cfg = RunConfig.from_yaml(run_dir / "config.yaml")
    _, examples = resolve_examples(cfg)
    metrics = compute_metrics(
        read_predictions(run_dir / "predictions.jsonl"),
        expected_ids=[ex.question_id for ex in examples],
        price_in=cfg.llm.price_input_per_mtok,
        price_out=cfg.llm.price_output_per_mtok,
    )
    env_path = run_dir / "env.json"
    metrics["run_name"] = cfg.run_name
    metrics["model"] = cfg.llm.model
    metrics["env_consistent"] = (
        json.loads(env_path.read_text()).get("consistent") if env_path.exists() else None
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def build_fewshot(cfg: RunConfig) -> FewShotRetriever:
    """Train-split retriever, checked for leakage against the *whole* evaluation split."""
    from bird_agent.embed import build_embedder

    fs = cfg.agent.fewshot
    assert fs is not None
    eval_all = load_examples(BirdSplit.locate(cfg.data.split, cfg.data.data_dir))
    return FewShotRetriever(
        build_embedder(fs.embedder),
        load_train(fs.train_file) if fs.train_file else load_train(),
        eval_db_ids={ex.db_id for ex in eval_all},
        eval_questions={ex.question for ex in eval_all},
        cache_dir=CACHE_DIR,
    )


def fewshot_record(cfg: RunConfig, fewshot: FewShotRetriever) -> dict[str, Any]:
    """The leakage guard's result plus the exact train file it ran on."""
    fs = cfg.agent.fewshot
    assert fs is not None
    path = Path(fs.train_file) if fs.train_file else DEFAULT_TRAIN_FILE
    return {
        **fewshot.leakage,
        "eval_split": cfg.data.split,
        "train_file": str(
            path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
        ),
        "train_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def linking_record(ex: BirdExample, split: BirdSplit, result: AgentResult) -> dict | None:
    """Compare the agent's linked schema with the gold SQL's (computed after the agent ran)."""
    if result.link is None:
        return None
    docs = load_column_docs(split.db_path(ex.db_id), split.description_dir(ex.db_id), CACHE_DIR)
    schema: dict[str, set[str]] = {}
    for d in docs:
        schema.setdefault(d.table.lower(), set()).add(d.column.lower())
    gold = sql_items(ex.gold_sql, schema)
    kept = set(result.link.columns)
    return {
        "gold_tables": sorted(gold.tables),
        "gold_columns": sorted(gold.columns),
        "missed_tables": sorted(gold.tables - result.link.tables),
        "missed_columns": sorted(gold.columns - kept),
        "n_kept_columns": len(kept),
        "n_schema_columns": len(docs),
    }


def process_example(ex: BirdExample, split: BirdSplit, agent: Agent, timeout_s: float) -> dict:
    db_path = split.db_path(ex.db_id)
    record: dict[str, Any] = {
        "question_id": ex.question_id,
        "db_id": ex.db_id,
        "difficulty": ex.difficulty,
        "question": ex.question,
    }
    try:
        result = agent.answer(ex.question, ex.evidence, db_path)
    except RateLimitExhausted:
        raise
    except LLMError as exc:
        # Recorded as incorrect; `--retry-errors` re-runs these on resume.
        return {
            **record,
            "status": "llm_error",
            "pred_sql": None,
            "correct": False,
            "error_trace": str(exc),
            "attempts": [],
            "wall_s": 0.0,
        }

    score = score_prediction(db_path, result.sql, ex.gold_sql, timeout_s=timeout_s)
    # Counterfactual without self-correction: the first attempt of the same run, scored
    # separately. This is what "fixed" / "broken" in metrics.json are measured against.
    first_sql = result.attempts[0].sql
    if first_sql == result.sql:
        first_correct = score.correct
    else:
        first_correct = score_prediction(
            db_path, first_sql, ex.gold_sql, timeout_s=timeout_s
        ).correct
    last = result.attempts[-1]
    agent_out = result.to_dict()
    extra = {
        k: agent_out[k]
        for k in ("linked_tables", "linked_columns", "matched_values", "fewshot_examples")
        if k in agent_out
    }
    link_eval = linking_record(ex, split, result)
    if link_eval is not None:
        extra["linking_eval"] = link_eval
    return {
        **extra,
        **record,
        "status": "done",
        "pred_sql": result.sql,
        "correct": score.correct,
        "first_attempt_correct": first_correct,
        "final_attempt": agent_out["final_attempt"],
        # Execution error of the final SQL (as scored), else the agent's last execution error.
        "error_trace": score.pred_error or last.exec_error,
        "gold_error": score.gold_error,
        "n_pred_rows": score.n_pred_rows,
        "n_gold_rows": score.n_gold_rows,
        "attempts": agent_out["attempts"],
        "wall_s": result.wall_s,
    }


def run(
    cfg: RunConfig,
    *,
    llm: LLM | None = None,
    retry_errors: bool = False,
    results_dir: Path = RESULTS_DIR,
) -> int:
    run_dir = results_dir / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.yaml"
    if cfg_path.exists() and RunConfig.from_yaml(cfg_path) != cfg:
        print(
            f"{cfg_path} exists with a different config. Refusing to mix results; "
            "choose a new run_name (or delete the directory yourself).",
            file=sys.stderr,
        )
        return 2
    cfg_path.write_text(cfg.to_yaml())
    # Built before env.json is written so the leakage guard's result is recorded with the session;
    # a failed guard raises LeakageError and the run never starts.
    fewshot = build_fewshot(cfg) if cfg.agent.fewshot is not None else None
    session = environment_info(cfg)
    if fewshot is not None:
        session["fewshot_leakage_check"] = fewshot_record(cfg, fewshot)
    _write_env(run_dir, session)

    split, examples = resolve_examples(cfg)
    pred_path = run_dir / "predictions.jsonl"
    previous = {p["question_id"]: p for p in read_predictions(pred_path)}
    finished = {qid for qid, p in previous.items() if p["status"] == "done" or not retry_errors}
    todo = [ex for ex in examples if ex.question_id not in finished]
    print(
        f"[{cfg.run_name}] {len(examples)} questions, {len(finished)} already done, "
        f"{len(todo)} to run"
    )

    agent = Agent(
        llm or build_llm(cfg.llm), cfg.agent, exec_timeout_s=cfg.eval.timeout_s, fewshot=fewshot
    )
    exit_code = 0
    start = time.perf_counter()
    with pred_path.open("a", encoding="utf-8") as out:
        for i, ex in enumerate(todo, 1):
            try:
                rec = process_example(ex, split, agent, cfg.eval.timeout_s)
            except RateLimitExhausted as exc:
                print(f"\nStopped: {exc}\nProgress saved; rerun the same command to resume.")
                exit_code = EXIT_RATE_LIMITED
                break
            out.write(json.dumps(rec) + "\n")
            out.flush()
            mark = "✓" if rec["correct"] else ("!" if rec["status"] != "done" else "✗")
            elapsed = time.perf_counter() - start
            print(f"  [{i}/{len(todo)}] q{ex.question_id} {mark}  ({elapsed:.0f}s)", flush=True)

    metrics = recompute_metrics(run_dir)
    o = metrics["overall"]
    ex_str = f"{o['ex']:.3f}" if o["ex"] is not None else "n/a"
    print(
        f"[{cfg.run_name}] done {metrics['n_done']}/{metrics['n_expected']}  EX={ex_str}  "
        f"cost=${metrics['cost_usd']['total']:.4f}"
    )
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-name", default=None, help="override run_name from the config")
    parser.add_argument("--subset", type=Path, default=None, help="override data.subset")
    parser.add_argument("--limit", type=int, default=None, help="override data.limit (smoke tests)")
    parser.add_argument(
        "--retry-errors", action="store_true", help="re-run questions whose LLM call failed"
    )
    args = parser.parse_args(argv)

    load_dotenv(PROJECT_ROOT / ".env")
    cfg = RunConfig.from_yaml(args.config)
    updates: dict[str, Any] = {}
    if args.subset is not None:
        updates["subset"] = args.subset
    if args.limit is not None:
        updates["limit"] = args.limit
    run_name = args.run_name
    if updates:
        cfg = cfg.model_copy(update={"data": cfg.data.model_copy(update=updates)})
        if run_name is None:
            # Never let a smoke test share a results directory with the real run.
            suffix = "".join(
                f"__{k}{Path(str(v)).stem if k == 'subset' else v}" for k, v in updates.items()
            )
            run_name = cfg.run_name + suffix
    if run_name:
        cfg = cfg.model_copy(update={"run_name": run_name})
    return run(cfg, retry_errors=args.retry_errors)


if __name__ == "__main__":
    raise SystemExit(main())
