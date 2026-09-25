"""Execute every gold SQL query once and record errors and runtimes.

    python scripts/check_gold.py            # writes results/_gold_check/gold_check.json

Gold queries that fail, time out or return no rows are worth knowing about before reading any
accuracy number: a failing gold query makes its question unanswerable under the official metric.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bird_agent.data import PROJECT_ROOT, BirdSplit, load_examples
from bird_agent.executor import execute_sql
from bird_agent.scorer import OFFICIAL_TIMEOUT_S


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--timeout", type=float, default=OFFICIAL_TIMEOUT_S)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "_gold_check")
    args = parser.parse_args()

    split = BirdSplit.locate(args.split)
    rows = []
    for i, ex in enumerate(load_examples(split), 1):
        res = execute_sql(split.db_path(ex.db_id), ex.gold_sql, timeout_s=args.timeout)
        rows.append(
            {
                "question_id": ex.question_id,
                "db_id": ex.db_id,
                "difficulty": ex.difficulty,
                "ok": res.ok,
                "timed_out": res.timed_out,
                "error": res.error,
                "n_rows": len(res.rows) if res.ok else None,
                "elapsed_s": round(res.elapsed_s, 4),
            }
        )
        if i % 200 == 0:
            print(f"{i} done", file=sys.stderr)

    times = sorted(r["elapsed_s"] for r in rows)
    summary = {
        "split": args.split,
        "timeout_s": args.timeout,
        "n": len(rows),
        "n_error": sum(not r["ok"] and not r["timed_out"] for r in rows),
        "n_timeout": sum(r["timed_out"] for r in rows),
        "n_empty_result": sum(r["ok"] and r["n_rows"] == 0 for r in rows),
        "n_over_5s": sum(t > 5 for t in times),
        "max_elapsed_s": times[-1],
        "failing_ids": [r["question_id"] for r in rows if not r["ok"]],
        "empty_result_ids": [r["question_id"] for r in rows if r["ok"] and r["n_rows"] == 0],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gold_check.json").write_text(
        json.dumps({"summary": summary, "per_question": rows}, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
