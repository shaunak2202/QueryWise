"""Error analysis of a run's failures: LLM pre-labels, human spot-check, report.

    python scripts/error_analysis.py label     --run selfcorrect_full   # resumable
    python scripts/error_analysis.py spotcheck --run selfcorrect_full --n 60
    #   -> fill the `human_label` column of docs/error_analysis/<run>_spotcheck.csv
    python scripts/error_analysis.py report    --run selfcorrect_full

Outputs go to results/error_analysis/<run>/. The labeller uses the run's own LLM config unless
--model is given, and every label records which model produced it.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from bird_agent.config import RunConfig
from bird_agent.data import PROJECT_ROOT
from bird_agent.error_analysis import CATEGORIES, build_case, label_case, to_json
from bird_agent.llm import RateLimitExhausted, build_llm
from bird_agent.metrics import read_predictions
from bird_agent.run import git_state, resolve_examples

RESULTS = PROJECT_ROOT / "results"
DOCS = PROJECT_ROOT / "docs" / "error_analysis"
CSV_FIELDS = [
    "question_id",
    "difficulty",
    "llm_category",
    "llm_explanation",
    "human_label",
    "human_note",
    "question",
    "evidence",
    "gold_sql",
    "pred_sql",
    "gold_rows_preview",
    "pred_rows_preview",
    "missed_columns",
]


def out_dir(run: str) -> Path:
    d = RESULTS / "error_analysis" / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_jsonl(path: Path) -> list[dict]:
    return read_predictions(path)


def cmd_label(args: argparse.Namespace) -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    cfg = RunConfig.from_yaml(RESULTS / args.run / "config.yaml")
    llm_cfg = cfg.llm.model_copy(update={"model": args.model}) if args.model else cfg.llm
    llm = build_llm(llm_cfg)
    split, examples = resolve_examples(cfg)
    by_id = {ex.question_id: ex for ex in examples}
    preds = {
        p["question_id"]: p for p in read_predictions(RESULTS / args.run / "predictions.jsonl")
    }
    failures = [preds[q] for q in sorted(preds) if not preds[q]["correct"]]

    d = out_dir(args.run)
    labels_path = d / "labels.jsonl"
    done = {r["question_id"] for r in read_jsonl(labels_path)}
    meta = {
        "run": args.run,
        "labeller_model": llm_cfg.model,
        "categories": CATEGORIES,
        **git_state(),
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    todo = [p for p in failures if p["question_id"] not in done][: args.limit]
    print(f"{len(failures)} failures, {len(done)} labelled, labelling {len(todo)}")
    with (d / "cases.jsonl").open("a") as cases_out, labels_path.open("a") as labels_out:
        for i, p in enumerate(todo, 1):
            ex = by_id[p["question_id"]]
            case = build_case(ex, p, split.db_path(ex.db_id))
            try:
                label = label_case(llm, case)
            except RateLimitExhausted as exc:
                print(f"Stopped: {exc}. Rerun to resume.")
                return 3
            cases_out.write(to_json(case) + "\n")
            labels_out.write(
                json.dumps({**json.loads(to_json(label)), "labeller_model": llm_cfg.model}) + "\n"
            )
            cases_out.flush()
            labels_out.flush()
            print(f"  [{i}/{len(todo)}] q{ex.question_id}: {label.category}", flush=True)
    return 0


def _load_labelled(run: str) -> list[dict]:
    d = RESULTS / "error_analysis" / run
    cases = {c["question_id"]: c for c in read_jsonl(d / "cases.jsonl")}
    labels = {r["question_id"]: r for r in read_jsonl(d / "labels.jsonl")}
    return [{**cases[q], **labels[q]} for q in sorted(labels) if q in cases]


def cmd_spotcheck(args: argparse.Namespace) -> int:
    path = DOCS / f"{args.run}_spotcheck.csv"
    if path.exists():
        with path.open() as f:
            if any(r.get("human_label") for r in csv.DictReader(f)):
                print(f"{path} already has human labels; refusing to overwrite.", file=sys.stderr)
                return 1
    rows = _load_labelled(args.run)
    rng = random.Random(args.seed)
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    # Proportional to category size, but at least `min_per_cat` from each non-empty category so
    # that small categories are checked too.
    chosen: list[dict] = []
    for _cat, items in sorted(by_cat.items()):
        quota = max(args.min_per_cat, round(args.n * len(items) / len(rows)))
        chosen += rng.sample(items, min(quota, len(items)))
    chosen.sort(key=lambda r: r["question_id"])
    DOCS.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in chosen:
            w.writerow(
                {
                    "question_id": r["question_id"],
                    "difficulty": r["difficulty"],
                    "llm_category": r["category"],
                    "llm_explanation": r["explanation"],
                    "human_label": "",
                    "human_note": "",
                    "question": r["question"],
                    "evidence": r["evidence"],
                    "gold_sql": r["gold_sql"],
                    "pred_sql": r["pred_sql"],
                    "gold_rows_preview": r["gold_rows_preview"],
                    "pred_rows_preview": r["pred_rows_preview"],
                    "missed_columns": "; ".join(r["missed_columns"]),
                }
            )
    print(f"Wrote {len(chosen)} rows to {path}. Valid human_label values: {', '.join(CATEGORIES)}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    rows = _load_labelled(args.run)
    preds = read_predictions(RESULTS / args.run / "predictions.jsonl")
    n_fail = sum(not p["correct"] for p in {p["question_id"]: p for p in preds}.values())
    counts = Counter(r["category"] for r in rows)

    human: dict[int, dict] = {}
    path = DOCS / f"{args.run}_spotcheck.csv"
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                label = (r.get("human_label") or "").strip()
                if label:
                    if label not in CATEGORIES:
                        print(
                            f"q{r['question_id']}: unknown human_label {label!r}", file=sys.stderr
                        )
                        return 1
                    human[int(r["question_id"])] = {"label": label, "note": r.get("human_note", "")}
    llm_by_id = {r["question_id"]: r for r in rows}
    agree = [q for q, h in human.items() if llm_by_id[q]["category"] == h["label"]]
    report = {
        "run": args.run,
        "n_failures": n_fail,
        "n_llm_labelled": len(rows),
        "labeller_models": sorted({r.get("labeller_model", "?") for r in rows}),
        "llm_category_counts": {c: counts.get(c, 0) for c in CATEGORIES},
        "n_human_checked": len(human),
        "share_human_checked": len(human) / len(rows) if rows else 0.0,
        "human_llm_agreement": len(agree) / len(human) if human else None,
        "human_category_counts_on_checked": dict(Counter(h["label"] for h in human.values())),
        "disagreements": [
            {"question_id": q, "llm": llm_by_id[q]["category"], "human": h["label"]}
            for q, h in sorted(human.items())
            if llm_by_id[q]["category"] != h["label"]
        ],
    }
    (out_dir(args.run) / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "disagreements"}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("label")
    p.add_argument("--run", required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--limit", type=int, default=None)
    p = sub.add_parser("spotcheck")
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--min-per-cat", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("report")
    p.add_argument("--run", required=True)
    args = parser.parse_args()
    return {"label": cmd_label, "spotcheck": cmd_spotcheck, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
