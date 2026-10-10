"""Post-hoc train/dev leakage check for few-shot runs made before env.json recorded the guard.

    python scripts/check_fewshot_leakage.py fewshot_dev100 fewshot_full

Runs made since then record the guard's result in env.json (``fewshot_leakage_check``). For older
runs this script (1) re-runs the same guard on the train file and the whole evaluation split, and
(2) checks every example the run actually put in a prompt, as recorded in predictions.jsonl
(``"db_id: question"``): its database must not be an evaluation database, its question must not
be an evaluation question, and it must exist in the train file. Written to
results/<run>/leakage_check.json with ``post_hoc: true``; the run's own files are not changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json

from bird_agent.config import RunConfig
from bird_agent.data import PROJECT_ROOT, BirdSplit, load_examples
from bird_agent.fewshot import DEFAULT_TRAIN_FILE, _norm, leakage_check, load_train
from bird_agent.metrics import read_predictions
from bird_agent.run import git_state

RESULTS = PROJECT_ROOT / "results"


def recorded_at_run_time(run: str) -> bool:
    env = json.loads((RESULTS / run / "env.json").read_text())
    return any("fewshot_leakage_check" in s for s in env.get("sessions", []))


def check(run: str) -> dict:
    cfg = RunConfig.from_yaml(RESULTS / run / "config.yaml")
    fs = cfg.agent.fewshot
    if fs is None:
        raise SystemExit(f"{run} is not a few-shot run")
    train_path = fs.train_file or DEFAULT_TRAIN_FILE
    train = load_train(train_path)
    evals = load_examples(BirdSplit.locate(cfg.data.split, cfg.data.data_dir))
    eval_dbs = {ex.db_id for ex in evals}
    eval_q = {_norm(ex.question) for ex in evals}
    guard = leakage_check(train, eval_dbs, {ex.question for ex in evals})

    train_keys = {(ex.db_id, _norm(ex.question)) for ex in train}
    used = bad_db = bad_q = not_in_train = 0
    for p in read_predictions(RESULTS / run / "predictions.jsonl"):
        for item in p.get("fewshot_examples") or []:
            db, _, question = item.partition(": ")
            used += 1
            bad_db += db in eval_dbs
            bad_q += _norm(question) in eval_q
            not_in_train += (db, _norm(question)) not in train_keys
    retrieved = {
        "n_examples_in_prompts": used,
        "from_eval_database": bad_db,
        "question_in_eval_split": bad_q,
        "not_found_in_train_file": not_in_train,
    }
    report = {
        "run": run,
        "post_hoc": True,
        "note": (
            "guard result also recorded at run time in env.json; this adds the per-example check"
            if recorded_at_run_time(run)
            else "guard result was not recorded at run time; re-checked afterwards"
        ),
        "guard_rerun": guard,
        "retrieved_examples": retrieved,
        "passed": guard["passed"] and used > 0 and not (bad_db or bad_q or not_in_train),
        "train_file": str(train_path.relative_to(PROJECT_ROOT)),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        **git_state(),
    }
    (RESULTS / run / "leakage_check.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    ok = True
    for run in args.runs:
        r = check(run)
        ok &= r["passed"]
        print(
            f"{run}: passed={r['passed']} guard={r['guard_rerun']} used={r['retrieved_examples']}"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
