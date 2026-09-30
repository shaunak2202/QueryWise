"""Why didn't schema linking help? Split end-to-end EX by whether linking kept every gold column.

    python scripts/analyze_linking.py baseline_full schemalink_full [schemalink_nodocs_full ...]

The first run is the full-schema reference; each further run must be a linking run (its
predictions carry ``linking_eval``). Groups are defined by the first linking run. The split
conditions on gold, so it is descriptive: it explains the net effect but is not achievable at
inference time. Written to results/comparisons/linking_recall_split.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(run: str) -> dict[int, dict]:
    with (RESULTS / run / "predictions.jsonl").open() as f:
        return {p["question_id"]: p for p in map(json.loads, filter(str.strip, f))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("linking_runs", nargs="+")
    args = parser.parse_args()

    runs = {name: load(name) for name in [args.reference, *args.linking_runs]}
    grouping = runs[args.linking_runs[0]]
    missed = {q for q, p in grouping.items() if p["linking_eval"]["missed_columns"]}
    groups = {"all_gold_columns_kept": set(grouping) - missed, "some_gold_column_missed": missed}

    out = {"grouped_by": args.linking_runs[0], "reference": args.reference, "groups": {}}
    for gname, ids in groups.items():
        out["groups"][gname] = {
            "n": len(ids),
            "ex": {
                name: sum(preds[q]["correct"] for q in ids) / len(ids)
                for name, preds in runs.items()
            },
        }
    path = RESULTS / "comparisons" / "linking_recall_split.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
