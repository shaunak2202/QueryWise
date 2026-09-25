# Plan

| Phase | Deliverable | Gate before moving on |
|---|---|---|
| 0 Setup & data | venv + `pyproject.toml`, `scripts/download_bird.py` (pinned SHA-256), `bird_agent.data` loader with `--limit`, stratified 100-id subset, CI (ruff + pytest), vendored official evaluator | tests green, subset committed |
| 1 Zero-shot baseline | `llm/` (one `LLM` protocol; Groq + Ollama backends; token/latency accounting), `executor` (read-only SQLite, timeout, row cap), `scorer` (matches official, tested), `run.py` writing `results/<run>/{config.yaml,env.json,predictions.jsonl,metrics.json}`, bootstrap CIs | subset run, then **cost/time estimate → ask** before full dev |
| 2 Schema linking | table/column docs from `database_description/*.csv` + sample values; local embeddings (CPU, sentence-transformers) + value matching; recall metric vs tables/columns parsed from gold SQL (`sqlglot`) | recall reported separately from EX |
| 3 Self-correction | retry loop on error / empty / suspicious result, K=3 default, every attempt logged; fixed-vs-broken counts | mocked-LLM tests |
| 4 Few-shot (optional) | retrieval over **train** split question/SQL pairs only (train.json pulled without the 8.9 GB DB archive if possible) | leakage test: no dev ids/SQL in the index |
| 5 Error analysis | LLM pre-labels failures of best config into fixed categories → CSV for human spot-check → table + 3 worked examples | spot-check share reported |
| README | `scripts/build_readme.py` fills results between markers from `results/`; `TBD` where unmeasured | — |

## Repo layout

```
configs/            one YAML per experiment (baseline.yaml, schema_link.yaml, selfcorrect.yaml, ...)
data/subsets/       committed id files (dev_100.json); data/bird/ and data/raw/ are gitignored
docs/               plan.md, decisions.md, error-analysis spot-check sheet
results/<run>/      config.yaml, env.json, predictions.jsonl, metrics.json  (committed)
scripts/            download_bird.py, build_readme.py
src/bird_agent/     data, subset, executor, scorer, llm/, prompts, schema, linker, agent, run, metrics
tests/              no network, no real LLM calls
third_party/bird_eval/  official BIRD evaluator (MIT), unmodified
```

## Budget checkpoints

Model candidate: `openai/gpt-oss-120b` on Groq ($0.15 / $0.60 per 1M in/out tokens, per
console.groq.com/docs/models on 2026-09-25). A full-dev run's cost and wall-clock time will be
*measured* from the 100-question subset run (actual tokens × 15.34) and shown before launching.
Groq rate limits (tokens/minute and tokens/day), not dollars, are the likely bottleneck.
