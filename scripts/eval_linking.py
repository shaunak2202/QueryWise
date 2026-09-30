"""Schema-linking recall on BIRD dev, with no LLM calls.

    python scripts/eval_linking.py                       # sweep; writes results/linking_eval/

For each question, the linker's kept tables/columns are compared with those referenced by the
gold SQL (parsed with sqlglot, see bird_agent.sql_items). Reported separately for the tuning
subset (dev_100) and the remaining 1434 held-out dev questions, so over-fitting the linker's
settings to the subset would be visible.
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from bird_agent.data import PROJECT_ROOT, BirdSplit, load_examples, load_id_file
from bird_agent.embed import build_embedder
from bird_agent.linker import SchemaLinker
from bird_agent.run import git_state
from bird_agent.sql_items import sql_items

SUBSET = PROJECT_ROOT / "data" / "subsets" / "dev_100.json"
OUT = PROJECT_ROOT / "results" / "linking_eval"
DEFAULT_TOP_K = [5, 10, 15, 20, 30]
DEFAULT_SIGNALS = ["embed", "embed+names", "all"]


def evaluate(linker: SchemaLinker, examples, split: BirdSplit) -> list[dict]:
    rows = []
    for ex in examples:
        db, ddir = split.db_path(ex.db_id), split.description_dir(ex.db_id)
        docs = linker.docs(db, ddir)
        schema: dict[str, set[str]] = {}
        for d in docs:
            schema.setdefault(d.table.lower(), set()).add(d.column.lower())
        gold = sql_items(ex.gold_sql, schema)
        link = linker.link(ex.question, ex.evidence, db, ddir)
        kept = set(link.columns)
        rows.append(
            {
                "question_id": ex.question_id,
                "difficulty": ex.difficulty,
                "gold_tables": sorted(gold.tables),
                "gold_columns": sorted(gold.columns),
                "missed_tables": sorted(gold.tables - link.tables),
                "missed_columns": sorted(gold.columns - kept),
                "n_kept_columns": len(kept),
                "n_schema_columns": len(docs),
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    gold_c = sum(len(r["gold_columns"]) for r in rows)
    gold_t = sum(len(r["gold_tables"]) for r in rows)
    return {
        "n": n,
        "table_recall_all_kept": sum(not r["missed_tables"] for r in rows) / n,
        "column_recall_all_kept": sum(not r["missed_columns"] for r in rows) / n,
        "table_recall_micro": 1 - sum(len(r["missed_tables"]) for r in rows) / gold_t,
        "column_recall_micro": 1 - sum(len(r["missed_columns"]) for r in rows) / gold_c,
        "kept_columns_mean": float(np.mean([r["n_kept_columns"] for r in rows])),
        "kept_fraction_mean": float(
            np.mean([r["n_kept_columns"] / r["n_schema_columns"] for r in rows])
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--top-k", type=int, nargs="+", default=DEFAULT_TOP_K)
    parser.add_argument("--signals", nargs="+", default=DEFAULT_SIGNALS)
    args = parser.parse_args()

    split = BirdSplit.locate("dev")
    examples = load_examples(split)
    tune_ids = set(load_id_file(SUBSET))
    embedder = build_embedder(args.embedder)
    OUT.mkdir(parents=True, exist_ok=True)

    sweep = []
    variants = {"embed": (False, False), "embed+names": (True, False), "all": (True, True)}
    variants = {v: variants[v] for v in args.signals}
    for k, (variant, (names, values)) in itertools.product(args.top_k, variants.items()):
        linker = SchemaLinker(embedder, top_k=k, use_names=names, use_values=values)
        rows = evaluate(linker, examples, split)
        entry = {
            "embedder": args.embedder,
            "top_k": k,
            "signals": variant,
            "dev_100": summarise([r for r in rows if r["question_id"] in tune_ids]),
            "dev_heldout_1434": summarise([r for r in rows if r["question_id"] not in tune_ids]),
            "dev_all": summarise(rows),
        }
        sweep.append(entry)
        s = entry["dev_100"]
        print(
            f"k={k:3} {variant:12} dev_100: tables {s['table_recall_all_kept']:.3f} "
            f"cols {s['column_recall_all_kept']:.3f} kept {s['kept_columns_mean']:.1f} cols "
            f"({100 * s['kept_fraction_mean']:.0f}%)",
            flush=True,
        )
        tag = f"k{k}_{variant.replace('+', '_')}"
        with (OUT / f"per_question_{tag}.jsonl").open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    full_sweep = args.top_k == DEFAULT_TOP_K and args.signals == DEFAULT_SIGNALS
    name = "linking_sweep.json" if full_sweep else "linking_sweep_partial.json"
    payload = {**git_state(), "embedder": args.embedder, "sweep": sweep}
    (OUT / name).write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
