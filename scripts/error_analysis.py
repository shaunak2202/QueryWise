"""Error analysis of a run's failures: LLM pre-labels, reviewed spot-check, report.

    python scripts/error_analysis.py label     --run selfcorrect_full   # resumable
    python scripts/error_analysis.py spotcheck --run selfcorrect_full --n 60
    #   -> fill `review_label` and `reviewer` (who checked: a person, or a named model) in
    #      docs/error_analysis/<run>_spotcheck.csv
    python scripts/error_analysis.py report    --run selfcorrect_full
    python scripts/error_analysis.py calibrate-cost --run selfcorrect_full   # see below

Outputs go to results/error_analysis/<run>/. The labeller uses the run's own LLM config unless
--model is given, and every label records which model produced it and its token usage;
cost.json totals them at the run's prices. Labels written before usage was recorded have no
usage: `calibrate-cost` re-sends a random sample of those cases to the same model (labels are
not changed) and writes an *estimate* for them to cost.json, kept apart from measured usage.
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
from bird_agent.error_analysis import (
    CATEGORIES,
    ErrorCase,
    build_case,
    cost_summary,
    label_case,
    labeller_messages,
    prompt_chars,
    review_adjusted_ci95,
    review_adjusted_shares,
    to_json,
)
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
    "review_label",
    "review_note",
    "reviewer",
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


def write_cost(run: str) -> dict:
    """(Re)write results/error_analysis/<run>/cost.json from the labels and any calibration."""
    cfg = RunConfig.from_yaml(RESULTS / run / "config.yaml")
    d = out_dir(run)
    cases = {c["question_id"]: ErrorCase(**c) for c in read_jsonl(d / "cases.jsonl")}
    calib_path = d / "cost_calibration.json"
    summary = cost_summary(
        read_jsonl(d / "labels.jsonl"),
        cases,
        price_in=cfg.llm.price_input_per_mtok,
        price_out=cfg.llm.price_output_per_mtok,
        calibration=json.loads(calib_path.read_text()) if calib_path.exists() else None,
    )
    (d / "cost.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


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
                cases_out.close()
                labels_out.close()
                write_cost(args.run)
                print(f"Stopped: {exc}. Rerun to resume.")
                return 3
            cases_out.write(to_json(case) + "\n")
            labels_out.write(
                json.dumps({**json.loads(to_json(label)), "labeller_model": llm_cfg.model}) + "\n"
            )
            cases_out.flush()
            labels_out.flush()
            print(f"  [{i}/{len(todo)}] q{ex.question_id}: {label.category}", flush=True)
    cost = write_cost(args.run)["measured"]
    print(f"measured labelling cost: ${cost['cost_usd']:.4f} over {cost['n_calls']} calls")
    return 0


def cmd_calibrate_cost(args: argparse.Namespace) -> int:
    """Estimate usage of labels written before usage was recorded, from a re-sent sample."""
    load_dotenv(PROJECT_ROOT / ".env")
    d = out_dir(args.run)
    meta = json.loads((d / "meta.json").read_text())
    cfg = RunConfig.from_yaml(RESULTS / args.run / "config.yaml")
    llm = build_llm(cfg.llm.model_copy(update={"model": meta["labeller_model"]}))
    cases = {c["question_id"]: ErrorCase(**c) for c in read_jsonl(d / "cases.jsonl")}
    unmeasured = [
        r["question_id"] for r in read_jsonl(d / "labels.jsonl") if "prompt_tokens" not in r
    ]
    if not unmeasured:
        print("every label has measured usage; nothing to estimate")
        return 0
    sample = random.Random(args.seed).sample(unmeasured, min(args.n, len(unmeasured)))
    pts, cts, chars = [], [], []
    for q in sample:
        try:
            c = llm.complete(labeller_messages(cases[q]))
        except RateLimitExhausted as exc:
            print(f"Stopped: {exc}")
            return 3
        pts.append(c.prompt_tokens)
        cts.append(c.completion_tokens)
        chars.append(prompt_chars(cases[q]))
    calibration = {
        "method": (
            f"re-sent {len(sample)} randomly sampled labelled cases (seed {args.seed}) to "
            f"{meta['labeller_model']}; prompt tokens scaled by each case's prompt length in "
            "characters, completion tokens = sample mean per call. Estimate, not measured usage."
        ),
        "sample_question_ids": sample,
        "prompt_tokens_per_char": sum(pts) / sum(chars),
        "completion_tokens_per_call_mean": sum(cts) / len(cts),
        "sample_prompt_tokens": pts,
        "sample_completion_tokens": cts,
        **git_state(),
    }
    (d / "cost_calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    print(json.dumps(write_cost(args.run), indent=2))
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
            if any(r.get("review_label") for r in csv.DictReader(f)):
                print(f"{path} already has review labels; refusing to overwrite.", file=sys.stderr)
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
                    "review_label": "",
                    "review_note": "",
                    "reviewer": "",
                    "question": r["question"],
                    "evidence": r["evidence"],
                    "gold_sql": r["gold_sql"],
                    "pred_sql": r["pred_sql"],
                    "gold_rows_preview": r["gold_rows_preview"],
                    "pred_rows_preview": r["pred_rows_preview"],
                    "missed_columns": "; ".join(r["missed_columns"]),
                }
            )
    print(f"Wrote {len(chosen)} rows to {path}. Valid review_label values: {', '.join(CATEGORIES)}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    rows = _load_labelled(args.run)
    preds = read_predictions(RESULTS / args.run / "predictions.jsonl")
    n_fail = sum(not p["correct"] for p in {p["question_id"]: p for p in preds}.values())
    counts = Counter(r["category"] for r in rows)

    reviews: dict[int, dict] = {}
    path = DOCS / f"{args.run}_spotcheck.csv"
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                label = (r.get("review_label") or "").strip()
                if not label:
                    continue
                if label not in CATEGORIES:
                    print(f"q{r['question_id']}: unknown review_label {label!r}", file=sys.stderr)
                    return 1
                reviewer = (r.get("reviewer") or "").strip()
                if not reviewer:
                    print(f"q{r['question_id']}: review_label without reviewer", file=sys.stderr)
                    return 1
                reviews[int(r["question_id"])] = {
                    "label": label,
                    "note": r.get("review_note", ""),
                    "reviewer": reviewer,
                }
    llm_by_id = {r["question_id"]: r for r in rows}
    agree = [q for q, h in reviews.items() if llm_by_id[q]["category"] == h["label"]]
    llm_counts = {c: counts.get(c, 0) for c in CATEGORIES}
    report = {
        "run": args.run,
        "n_failures": n_fail,
        "n_llm_labelled": len(rows),
        "labeller_models": sorted({r.get("labeller_model", "?") for r in rows}),
        "llm_category_counts": llm_counts,
        "reviewers": sorted({h["reviewer"] for h in reviews.values()}),
        "n_reviewed": len(reviews),
        "share_reviewed": len(reviews) / len(rows) if rows else 0.0,
        "review_llm_agreement": len(agree) / len(reviews) if reviews else None,
        "review_category_counts_on_sample": dict(Counter(h["label"] for h in reviews.values())),
        # Sample is stratified by LLM label, so shares are re-weighted to the full failure set.
        "review_adjusted_category_shares": review_adjusted_shares(
            llm_counts, [(llm_by_id[q]["category"], h["label"]) for q, h in reviews.items()]
        )
        if reviews
        else None,
        "review_adjusted_ci95_stratified_bootstrap": review_adjusted_ci95(
            llm_counts, [(llm_by_id[q]["category"], h["label"]) for q, h in reviews.items()]
        )
        if reviews
        else None,
        "labelling_cost": write_cost(args.run),
        "disagreements": [
            {"question_id": q, "llm": llm_by_id[q]["category"], "review": h["label"]}
            for q, h in sorted(reviews.items())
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
    p = sub.add_parser("calibrate-cost")
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    return {
        "label": cmd_label,
        "spotcheck": cmd_spotcheck,
        "report": cmd_report,
        "calibrate-cost": cmd_calibrate_cost,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
