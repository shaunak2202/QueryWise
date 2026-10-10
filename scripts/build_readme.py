"""Regenerate the results section of README.md from results/.

    python scripts/build_readme.py          # rewrite README.md in place
    python scripts/build_readme.py --check  # exit 1 if README.md is out of date

Every number between the RESULTS markers comes from a metrics.json file. A configuration that has
not been measured shows TBD. Partial runs and runs whose env.json is not consistent (dirty tree,
resumed across commits or models) are labelled rather than hidden.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RESULTS = ROOT / "results"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
TUNING_SUBSET = ROOT / "data" / "subsets" / "dev_100.json"

# (role, run_name) per table. Add a row here when a new configuration is introduced. What a row
# contains is generated from the run's recorded config.yaml (see `describe`), never hand-typed.
TABLES: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "Full BIRD dev (1534 questions)",
        [
            ("baseline", "baseline_full"),
            ("ablation", "annotated_plain_full"),
            ("ablation", "annotated_docs_full"),
            ("ablation", "schemalink_nodocs_full"),
            ("stack", "schemalink_full"),
            ("stack", "selfcorrect_full"),
            ("stack", "fewshot_full"),
            ("ablation", "fewshot_fullschema"),
        ],
    ),
    (
        "Iteration subset `dev_100` (60 simple / 30 moderate / 10 challenging)",
        [
            ("baseline", "baseline_dev100"),
            ("ablation", "annotated_plain_dev100"),
            ("ablation", "annotated_docs_dev100"),
            ("ablation", "schemalink_nodocs_dev100"),
            ("stack", "schemalink_dev100"),
            ("stack", "selfcorrect_dev100"),
            ("stack", "fewshot_dev100"),
        ],
    ),
]
ERROR_ANALYSIS_RUN = "fewshot_fullschema"  # the final system's failures are the ones analysed
COMPONENTS_LEGEND = (
    "Row contents are generated from each run's `config.yaml`. *Raw DDL* = the database's CREATE "
    "TABLE statements; *annotated schema* = CREATE TABLE statements rebuilt from column metadata "
    "(types, keys); *column docs* = BIRD's per-column descriptions and sample values, as a "
    "comment on each column; *schema linking (top-k)* = pruned to "
    "the top-k embedding matches plus name/value matches and join keys; *self-correction* = retry "
    "with execution feedback on error / timeout / empty / all-NULL results; *few-shot* = k "
    "similar question/SQL pairs from the BIRD **train** split (other databases)."
)

TBD = "TBD"


def load_metrics(run_name: str) -> dict[str, Any] | None:
    path = RESULTS / run_name / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def fmt_acc(block: dict[str, Any] | None, *, with_ci: bool = True) -> str:
    if not block or block.get("ex") is None:
        return TBD
    s = f"{100 * block['ex']:.1f}"
    if with_ci and block.get("ci95"):
        lo, hi = block["ci95"]
        s += f" [{100 * lo:.1f}, {100 * hi:.1f}]"
    return s


def fmt_num(value: float | None, spec: str) -> str:
    return TBD if value is None else format(value, spec)


def describe(run_name: str) -> str | None:
    """What a run contains, read from its recorded config.yaml (None if the run doesn't exist)."""
    path = RESULTS / run_name / "config.yaml"
    if not path.exists():
        return None
    agent = yaml.safe_load(path.read_text())["agent"]
    parts = ["annotated schema" if agent.get("schema_format") == "annotated" else "raw DDL"]
    docs = [
        name
        for key, name in (("descriptions", "descriptions"), ("sample_values", "sample values"))
        if agent.get(key)
    ]
    if len(docs) == 2:
        parts.append("column docs")
    elif docs:
        parts.append(f"column {docs[0]}")
    if agent.get("linking"):
        parts.append(f"schema linking (top-{agent['linking']['top_k']})")
    if agent.get("correction"):
        parts.append(f"self-correction (≤{agent['correction']['max_attempts']} attempts)")
    if agent.get("fewshot"):
        parts.append(f"few-shot (k={agent['fewshot']['k']}, train)")
    return " + ".join(parts)


def row(label: str, run_name: str) -> str:
    contents = describe(run_name)
    if contents is not None:
        label = f"{label}: {contents}"
    m = load_metrics(run_name)
    if m is None:
        return f"| {label} | {' | '.join([TBD] * 8)} |"
    notes = []
    if not m["complete"]:
        notes.append(f"partial: {m['n_done']}/{m['n_expected']}")
    if m.get("env_consistent") is False:
        notes.append("env inconsistent†")
    if m.get("n_llm_errors"):
        notes.append(f"{m['n_llm_errors']} LLM errors counted wrong")
    name = f"{label} (`{run_name}`)" + (f" ({'; '.join(notes)})" if notes else "")
    tiers = m["by_difficulty"]
    cells = [
        fmt_acc(m["overall"]),
        fmt_acc(tiers["simple"], with_ci=False),
        fmt_acc(tiers["moderate"], with_ci=False),
        fmt_acc(tiers["challenging"], with_ci=False),
        fmt_num(m["latency_s"]["mean"], ".1f"),
        fmt_num(m["latency_s"]["p95"], ".1f"),
        fmt_num(m["tokens_per_question"]["total_mean"], ",.0f"),
        fmt_num(m["cost_usd"]["per_question_mean"], ".5f"),
    ]
    return f"| {name} | {' | '.join(cells)} |"


def leakage_line(runs: list[str]) -> str:
    """Train/dev leakage guard result per few-shot run, from env.json (recorded when the run
    started) or, for runs made before that was recorded, the post-hoc leakage_check.json."""
    items = []
    for run in runs:
        env_path, post = RESULTS / run / "env.json", RESULTS / run / "leakage_check.json"
        if not env_path.exists():
            continue
        recs = [
            s["fewshot_leakage_check"]
            for s in json.loads(env_path.read_text()).get("sessions", [])
            if "fewshot_leakage_check" in s
        ]
        if recs:
            ok, where = all(r["passed"] for r in recs), f"`results/{run}/env.json`"
        elif post.exists():
            ok, where = (
                json.loads(post.read_text())["passed"],
                f"`results/{run}/leakage_check.json`",
            )
            where += ", checked post hoc"
        else:
            ok, where = None, "not recorded"
        verdict = {True: "passed", False: "FAILED", None: "unknown"}[ok]
        items.append(f"`{run}` {verdict} ({where})")
    if not items:
        return ""
    return (
        "Few-shot train/dev leakage guard (no shared database or question with the whole dev "
        "split; every retrieved example comes from train): " + "; ".join(items) + "."
    )


def error_analysis_section(run: str = ERROR_ANALYSIS_RUN) -> list[str]:
    """Failure categories from scripts/error_analysis.py report (LLM labels + reviewed sample)."""
    path = RESULTS / "error_analysis" / run / "report.json"
    if not path.exists():
        return [f"**Error analysis** (`{run}`): TBD"]
    r = json.loads(path.read_text())
    adjusted = r.get("review_adjusted_category_shares") or {}
    ci = r.get("review_adjusted_ci95_stratified_bootstrap") or {}
    n = r["n_llm_labelled"]
    reviewers = ", ".join(r["reviewers"]) or "nobody yet"
    agreement = r.get("review_llm_agreement")
    lines = [
        f"**Error analysis** (`{run}`: {r['n_failures']} failures, {n} labelled by "
        f"{', '.join(r['labeller_models'])}; {r['n_reviewed']} spot-checked by {reviewers}"
        + (f", agreeing with the LLM label on {pct(agreement)}%" if agreement is not None else "")
        + "; `results/error_analysis/`)",
        "",
        "| category | LLM label: failures | LLM label: % | spot-check adjusted % [95% CI] |",
        "|---|---|---|---|",
    ]
    for cat, count in sorted(r["llm_category_counts"].items(), key=lambda kv: -kv[1]):
        adj = adjusted.get(cat)
        cell = TBD if adj is None else pct(adj)
        if adj is not None and ci.get(cat):
            cell += f" [{pct(ci[cat][0])}, {pct(ci[cat][1])}]"
        lines.append(f"| {cat} | {count} | {pct(count / n)} | {cell} |")
    lines += [
        "",
        "*Adjusted %* re-weights the spot-check to all failures: the sample is stratified by LLM "
        "label, so each LLM category's reviewed rows stand for that category's share of failures. "
        "CI: bootstrap resampling reviewed rows within each LLM-label stratum; a category the "
        "reviewer never assigned gets a degenerate 0.0 interval, which does not mean it is absent. "
        "*gold_ambiguous_or_wrong* also covers predictions whose only difference is returned "
        "columns or format the question does not pin down, which EX still scores as wrong.",
    ]
    return lines


def official_rescore_line() -> str:
    """Agreement with the vendored official evaluator (scripts/official_rescore.py)."""
    paths = sorted((RESULTS / "_official_rescore").glob("*.json"))
    if not paths:
        return ""
    recs = [json.loads(p.read_text()) for p in paths]
    agree = [r for r in recs if not r["disagreements"]]
    retried = sum(len(r.get("disagreements_under_parallel_load", [])) for r in recs)
    line = (
        f"Independent check (`scripts/official_rescore.py`, `results/_official_rescore/`): the "
        f"vendored official BIRD evaluator reproduces every question's score in {len(agree)} of "
        f"{len(recs)} full-dev runs"
    )
    if retried:
        line += (
            f" ({retried} question{'s' if retried != 1 else ''} timed out only under parallel "
            "load and matched when re-run alone)"
        )
    bad = [f"`{r['run']}` ({len(r['disagreements'])})" for r in recs if r["disagreements"]]
    if bad:
        line += f"; disagreements remain in {', '.join(bad)}"
    return line + "."


def gold_check_line() -> str:
    path = RESULTS / "_gold_check" / "gold_check.json"
    if not path.exists():
        return ""
    s = json.loads(path.read_text())["summary"]
    ids = ", ".join(f"q{i}" for i in s["failing_ids"]) or "none"
    return (
        f"Gold-SQL check (`results/_gold_check/`): of {s['n']} gold queries, {s['n_error']} error "
        f"and {s['n_timeout']} exceed the official {s['timeout_s']:g} s timeout ({ids}); those "
        f"questions score 0 for every configuration."
    )


def pct(x: float | None) -> str:
    return TBD if x is None else f"{100 * x:.1f}"


def recall_summary(rows: list[dict]) -> dict[str, float]:
    """Recall over per-question linking rows (same definitions as scripts/eval_linking.py)."""
    n = len(rows)
    gold_c = sum(len(r["gold_columns"]) for r in rows)
    return {
        "table_recall_all_kept": sum(not r["missed_tables"] for r in rows) / n,
        "column_recall_all_kept": sum(not r["missed_columns"] for r in rows) / n,
        "column_recall_micro": 1 - sum(len(r["missed_columns"]) for r in rows) / gold_c,
        "kept_columns_mean": sum(r["n_kept_columns"] for r in rows) / n,
        "kept_fraction_mean": sum(r["n_kept_columns"] / r["n_schema_columns"] for r in rows) / n,
    }


def linking_section() -> list[str]:
    """Schema-linking recall: offline sweep (no LLM) plus the end-to-end run's split of EX.

    Numbers are computed from the per-question files, not copied from linking_sweep.json (which
    supplies only the linker commit), so the table always matches the data committed beside it.
    Any disagreement with the sweep's own summaries is flagged.
    """
    path = RESULTS / "linking_eval" / "linking_sweep.json"
    if not path.exists():
        return ["**Schema-linking recall**: TBD"]
    payload = json.loads(path.read_text())
    if isinstance(payload, list):  # sweep written before the linker version was recorded
        return ["**Schema-linking recall**: TBD (sweep predates current linker; rerun)"]
    tune_ids = {int(q) for q in json.loads(TUNING_SUBSET.read_text())["question_ids"]}
    lines = [
        "**Schema-linking recall** (gold = tables/columns referenced by gold SQL; "
        "`results/linking_eval/`; settings chosen on `dev_100`, other 1434 questions held out; "
        f"linker at commit `{str(payload.get('git_commit'))[:7]}`"
        f"{', dirty tree†' if payload.get('git_dirty') else ''})",
        "",
        "| top-k | signals | split | all gold tables kept | all gold columns kept "
        "| column recall (micro) | columns kept (mean, % of schema) |",
        "|---|---|---|---|---|---|---|",
    ]
    stale = []
    for e in payload["sweep"]:
        if e["signals"] != "all" and e["top_k"] != 20:
            continue
        tag = f"k{e['top_k']}_{e['signals'].replace('+', '_')}"
        pq = RESULTS / "linking_eval" / f"per_question_{tag}.jsonl"
        rows = [json.loads(line) for line in pq.read_text().splitlines() if line.strip()]
        splits = {
            "dev_100": [r for r in rows if r["question_id"] in tune_ids],
            "dev_heldout_1434": [r for r in rows if r["question_id"] not in tune_ids],
        }
        for split, split_rows in splits.items():
            m = recall_summary(split_rows)
            if any(abs(v - e[split][k]) > 1e-9 for k, v in m.items()):
                stale.append(f"{tag}/{split}")
            lines.append(
                f"| {e['top_k']} | {e['signals']} | {split} | {pct(m['table_recall_all_kept'])} "
                f"| {pct(m['column_recall_all_kept'])} | {pct(m['column_recall_micro'])} "
                f"| {m['kept_columns_mean']:.1f} ({pct(m['kept_fraction_mean'])}%) |"
            )
    if stale:
        lines += [
            "",
            "⚠ Per-question files disagree with `linking_sweep.json` for "
            f"{', '.join(stale)}; they come from different linker runs. Rerun "
            "`scripts/eval_linking.py`.",
        ]
    run = load_metrics("schemalink_dev100")
    sl = run.get("schema_linking") if run else None
    if sl:
        full, miss = sl["ex_when_all_gold_columns_kept"], sl["ex_when_some_gold_column_missed"]
        lines += [
            "",
            f"In `schemalink_dev100`, EX is {pct(full['ex'])}% on the {full['n']} questions where "
            f"every gold column was kept and {pct(miss['ex'])}% on the {miss['n']} where at least "
            "one was missed.",
        ]
    return lines


COMPARISON_HEADER = [
    "| comparison | n | EX diff (pts) [95% CI] | fixed | broken | McNemar p |",
    "|---|---|---|---|---|---|",
]


def comparison_row(c: dict[str, Any]) -> str:
    lo, hi = c["diff_ci95_paired_bootstrap"]
    p = c["mcnemar_exact_p"]
    return (
        f"| `{c['other']}` vs `{c['base']}` | {c['n_common']} | {100 * c['diff']:+.1f} "
        f"[{100 * lo:+.1f}, {100 * hi:+.1f}] | {c['fixed']} | {c['broken']} "
        f"| {'<0.001' if p < 0.001 else f'{p:.3f}'} |"
    )


def comparisons_section() -> list[str]:
    """Paired comparisons (scripts/compare_runs.py): against each table's baseline, then every
    other full-dev comparison (steps of the stack and ablations), so prose never cites a number
    that isn't in a generated table."""
    paths = sorted((RESULTS / "comparisons").glob("*__vs__*.json"))
    if not paths:
        return ["**Paired comparisons**: TBD"]
    comps = [json.loads(p.read_text()) for p in paths]
    vs_base = [
        c for base in ("baseline_full", "baseline_dev100") for c in comps if c["base"] == base
    ]
    others = [c for c in comps if not c["base"].startswith("baseline") and c["n_common"] == 1534]
    lines = [
        "**Paired comparisons vs. the zero-shot baseline** (same questions; paired bootstrap 95% "
        "CI of the EX difference; exact McNemar test; `results/comparisons/`)",
        "",
        *COMPARISON_HEADER,
        *(comparison_row(c) for c in vs_base),
    ]
    if others:
        lines += [
            "",
            "**Other paired comparisons on full dev** (each step of the stack, and ablations; "
            "same method)",
            "",
            *COMPARISON_HEADER,
            *(comparison_row(c) for c in others),
        ]
    return lines


def linking_split_section() -> list[str]:
    path = RESULTS / "comparisons" / "linking_recall_split.json"
    if not path.exists():
        return []
    d = json.loads(path.read_text())
    runs = list(next(iter(d["groups"].values()))["ex"])
    lines = [
        f"**Where linking helps and hurts** (full dev, grouped by whether `{d['grouped_by']}` kept "
        "every gold column; conditioned on gold, so descriptive only; "
        "`scripts/analyze_linking.py`)",
        "",
        "| group | n | " + " | ".join(f"EX `{r}`" for r in runs) + " |",
        "|---|---|" + "---|" * len(runs),
    ]
    for gname, g in d["groups"].items():
        cells = " | ".join(pct(g["ex"][r]) for r in runs)
        lines.append(f"| {gname.replace('_', ' ')} | {g['n']} | {cells} |")
    return lines


CORRECTION_RUNS = ["selfcorrect_dev100", "selfcorrect_full"]


def correction_section() -> list[str]:
    """Fixed vs broken by self-correction, against each question's own first attempt."""
    lines = [
        "**Self-correction** (retry on error / timeout / empty / all-NULL result, up to 3 "
        "attempts; *fixed* = first attempt wrong, final right; *broken* = the reverse; both EX "
        "columns use the questions whose LLM calls succeeded)",
        "",
        "| run | first-attempt EX | final EX | questions retried | fixed | broken | net |",
        "|---|---|---|---|---|---|---|",
    ]
    for run_name in CORRECTION_RUNS:
        m = load_metrics(run_name)
        sc = m.get("self_correction") if m else None
        if not sc:
            lines.append(f"| `{run_name}` | {' | '.join([TBD] * 6)} |")
            continue
        partial = "" if m["complete"] else f" (partial: {m['n_done']}/{m['n_expected']})"
        lines.append(
            f"| `{run_name}`{partial} | {fmt_acc(sc['first_attempt'])} "
            f"| {fmt_acc(sc['final_attempt'])} "
            f"| {sc['n_retried']} / {sc['n']} | {sc['fixed']} | {sc['broken']} "
            f"| {sc['net']:+d} |"
        )
    return lines


def render() -> str:
    header = (
        "| Configuration | EX % [95% CI] | simple | moderate | challenging "
        "| latency mean (s) | latency p95 (s) | tokens / q | cost / q (USD) |\n"
        "|---|---|---|---|---|---|---|---|---|"
    )
    parts = ["_Generated by `scripts/build_readme.py` from `results/`. Do not edit by hand._", ""]
    for title, rows in TABLES:
        parts += [f"**{title}**", "", header, *(row(label, name) for label, name in rows), ""]
    parts += [
        "EX = execution accuracy under BIRD's official rule. CIs: percentile bootstrap over "
        "questions, 10,000 resamples. Per-tier numbers on `dev_100` rest on 60 / 30 / 10 "
        "questions and are very noisy. Latency excludes client-side rate-limit waits. "
        "† = dirty git tree or resumed across commits/models (see the run's `env.json`).",
        "",
        COMPONENTS_LEGEND,
    ]
    fewshot_runs = [
        name
        for _, rows in TABLES
        for _, name in rows
        if describe(name) and "few-shot" in describe(name)
    ]
    if line := leakage_line(fewshot_runs):
        parts += ["", line]
    parts += ["", *comparisons_section()]
    parts += ["", *linking_section()]
    if split := linking_split_section():
        parts += ["", *split]
    parts += ["", *correction_section()]
    parts += ["", *error_analysis_section()]
    if line := gold_check_line():
        parts += ["", line]
    if line := official_rescore_line():
        parts += ["", line]
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        print("README.md is missing the RESULTS markers", file=sys.stderr)
        return 1
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    new = f"{before}{START}\n{render()}\n{END}{after}"
    if args.check:
        if new != text:
            print("README.md results section is out of date; run scripts/build_readme.py")
            return 1
        return 0
    README.write_text(new, encoding="utf-8")
    print("README.md results section regenerated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
