"""Re-score runs with the vendored *official* BIRD evaluator, independently of bird_agent.scorer.

    python scripts/official_rescore.py baseline_full fewshot_fullschema ...

Calls ``third_party/bird_eval/evaluation.py`` unchanged (``run_sqls_parallel`` -> ``execute_model``
-> ``execute_sql``: set equality of fetched rows, 30 s timeout via func_timeout) on each run's final
SQL. Only the multiprocessing start method is set to ``fork``; under macOS's default ``spawn``
the official pool is very slow. The official code opens databases read-write, so it runs on a
temporary copy of the dev databases. Per run, results/_official_rescore/<run>.json records the
official EX and every question where it disagrees with the run's own ``correct`` flag; questions
that disagree under parallel load are re-run alone first, and both lists are kept.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
from pathlib import Path

from bird_agent.data import PROJECT_ROOT, BirdSplit, load_examples
from bird_agent.metrics import read_predictions
from bird_agent.run import git_state

sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "bird_eval"))
import evaluation as official

OUT = PROJECT_ROOT / "results" / "_official_rescore"


def rescore(run: str, db_root: Path, examples: dict, cpus: int) -> dict:
    preds = {
        p["question_id"]: p
        for p in read_predictions(PROJECT_ROOT / "results" / run / "predictions.jsonl")
    }
    ids = sorted(preds)
    sqls = [(preds[i]["pred_sql"] or "", examples[i].gold_sql) for i in ids]
    places = [str(db_root / examples[i].db_id / f"{examples[i].db_id}.sqlite") for i in ids]
    official.exec_result = []
    official.run_sqls_parallel(sqls, places, num_cpus=cpus, meta_time_out=30.0)
    res = {r["sql_idx"]: bool(r["res"]) for r in official.exec_result}
    off = {ids[k]: v for k, v in res.items()}
    ours = {i: bool(preds[i]["correct"]) for i in ids}
    disagree = [i for i in ids if off.get(i) != ours[i]]
    # The 30 s budget covers predicted + gold SQL, so a slow pair can time out only because other
    # workers compete for CPU. Re-run each disagreement alone, as the official code would serially.
    for i in disagree:
        r = official.execute_model(*sqls[ids.index(i)], places[ids.index(i)], 0, 30.0)
        off[i] = bool(r["res"])
    remaining = [i for i in disagree if off[i] != ours[i]]
    return {
        "run": run,
        "n": len(ids),
        "official_correct": sum(off.values()),
        "official_ex": sum(off.values()) / len(ids),
        "run_ex": sum(ours.values()) / len(ids),
        "disagreements_under_parallel_load": disagree,
        "disagreements": remaining,
        **git_state(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--cpus", type=int, default=8)
    args = parser.parse_args()
    mp.set_start_method("fork", force=True)
    split = BirdSplit.locate("dev")
    examples = {ex.question_id: ex for ex in load_examples(split)}
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        db_root = Path(tmp) / "dev_databases"
        shutil.copytree(split.db_path(examples[0].db_id).parents[1], db_root)
        for run in args.runs:
            r = rescore(run, db_root, examples, args.cpus)
            (OUT / f"{run}.json").write_text(json.dumps(r, indent=2) + "\n")
            ok &= not r["disagreements"]
            print(
                f"{run}: official EX {r['official_ex']:.4f}, run EX {r['run_ex']:.4f}, "
                f"disagreements {len(r['disagreements'])}",
                flush=True,
            )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
