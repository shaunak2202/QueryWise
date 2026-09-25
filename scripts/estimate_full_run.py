"""Estimate time and cost of a full-dev run from a measured subset run.

    python scripts/estimate_full_run.py --run baseline_dev100 [--ollama-run baseline_ollama_dev10]

Every input except the provider limits and prices below is read from results/<run>/metrics.json.
Output is written to results/<run>/full_run_estimate.json and printed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL_DEV_N = 1534

# Groq free tier for openai/gpt-oss-120b: RPD and TPM confirmed from this account's
# x-ratelimit-* response headers (2026-09-25); RPM and TPD from console.groq.com/docs/rate-limits.
GROQ_FREE = {"rpm": 30, "rpd": 1000, "tpm": 8000, "tpd": 200_000}


def load(run: str) -> dict:
    return json.loads((ROOT / "results" / run / "metrics.json").read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="measured Groq subset run")
    parser.add_argument("--ollama-run", default=None, help="measured local Ollama run")
    parser.add_argument("--n", type=int, default=FULL_DEV_N)
    args = parser.parse_args()

    m = load(args.run)
    n = args.n
    tok_q = m["tokens_per_question"]["total_mean"]
    calls_q = m["llm_calls_per_question_mean"]
    lat_q = m["latency_s"]["mean"]
    cost_q = m["cost_usd"]["per_question_mean"]
    total_tokens = n * tok_q
    total_calls = n * calls_q

    days_by_tpd = total_tokens / GROQ_FREE["tpd"]
    days_by_rpd = total_calls / GROQ_FREE["rpd"]
    minutes_by_tpm = total_tokens / GROQ_FREE["tpm"]
    free_days = max(days_by_tpd, days_by_rpd, minutes_by_tpm / 1440)

    est: dict = {
        "source_run": args.run,
        "source_n": m["n_done"],
        "full_n": n,
        "measured_per_question": {
            "tokens_mean": tok_q,
            "llm_calls_mean": calls_q,
            "latency_s_mean": lat_q,
            "cost_usd_mean": cost_q,
        },
        "a_groq_free": {
            "limits": GROQ_FREE,
            "cost_usd": 0.0,
            "binding_limit": "tokens/day" if days_by_tpd >= days_by_rpd else "requests/day",
            "calendar_days": free_days,
            "calendar_days_rounded_up": math.ceil(free_days),
        },
        "b_groq_developer": {
            "cost_usd": n * cost_q,
            # Sequential runner: wall-clock is n x measured latency if the tier's limits don't bind.
            "hours_if_unthrottled_sequential": n * lat_q / 3600,
            "tpm_needed_for_that_pace": tok_q / lat_q * 60 if lat_q else None,
            "note": "Developer-tier limits are unpublished; see console.groq.com/settings/limits",
        },
    }
    if args.ollama_run:
        o = load(args.ollama_run)
        est["c_ollama_local"] = {
            "source_run": args.ollama_run,
            "source_n": o["n_done"],
            "model": o["model"],
            "latency_s_mean": o["latency_s"]["mean"],
            "hours": n * o["latency_s"]["mean"] / 3600,
            "cost_usd": 0.0,
            "subset_ex_for_reference": o["overall"]["ex"],
        }

    out = ROOT / "results" / args.run / "full_run_estimate.json"
    out.write_text(json.dumps(est, indent=2) + "\n")
    print(json.dumps(est, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
