# Analysis

The tables this refers to are under "Full results" in the [README](../README.md#full-results).

## What worked, what didn't

*Read with the paired-comparison table: runs answer the same questions, so differences are tested
per question (paired bootstrap + McNemar), not by comparing overlapping intervals.*

- **Column documentation helped; pruning did not.** Giving the model BIRD's per-column
  descriptions and sample values over the *full* schema (`annotated_docs_full`) is the only schema
  change whose paired difference from the baseline excludes zero. The synthesised schema format by
  itself changes nothing (`annotated_plain_full`, the format control).
- **Schema linking did not pay for itself, and once few-shot was on it hurt.** On its own it was a
  wash, and the recall split shows why: where the linker kept every column the gold SQL uses, the
  linked prompt beat the full-schema baseline; on the minority where it dropped a needed column,
  accuracy collapsed, and the two effects cancel. With self-correction and few-shot added, the same
  stack over the full schema (`fewshot_fullschema`) beats the linked one (`fewshot_full`) in a
  paired test, so the best configuration uses no linking. Pruning still roughly halves prompt
  tokens (see tokens / q), the only argument left for it. The subset also flattered the linker:
  recall on `dev_100` (where its settings were chosen) is higher than on the 1434 held-out
  questions.
- **Self-correction is a small, clean win.** Retrying only when execution gives an error, empty
  result or all-NULL result fixed some first-attempt failures and, measured against each question's
  own first attempt, broke none. Few questions trigger a retry at all, which caps the possible gain:
  most wrong answers execute fine and return a plausible but wrong result.
- **Few-shot retrieval from the train split was the largest single step.** Adding three similar
  train question/SQL pairs on top of self-correction is the biggest paired gain in the stack. The
  examples come only from train databases; the leakage guard and a check of every example actually
  used are recorded (see the leakage line under the README tables).
- **The 100-question subset was too noisy to rank techniques.** Several ablations that looked like
  gains on `dev_100` vanished on the full set. All conclusions above come from full-dev runs.

## Error analysis

The final system's (`fewshot_fullschema`) failures were each given one category by an LLM, and a
stratified sample was then re-labelled by a second reviewer: **Claude (a model), not a human**.
The error table in the README shows both the LLM's labels and the reviewer-adjusted estimate for all failures.

- **The largest category, by either labeller, is not a model error in the usual sense.**
  `gold_ambiguous_or_wrong` covers gold SQL that is arguably wrong (for example averaging a time
  string, joining on row ids, or counting rows where the question asks for people) and questions
  that leave the returned columns or format open (an extra id column, a name instead of an id,
  `0` instead of `'NO'`). Execution accuracy scores both as wrong. The reviewer put more failures
  here than the LLM did, so the measured EX understates how often the system's answer is
  defensible. That is consistent with the known noise in this dev release.
- **Among clear model errors, wrong filter values and misread evidence lead:** a stored literal
  spelled differently from the question ('40' vs '0040', 'Serie A' vs 'Italy Serie A'), NULLs
  sorting first, an invented filter, or an evidence hint ignored in favour of a plausible column.
  These are also the errors execution-triggered self-correction cannot see, because the query runs
  and returns rows.
- **The two labellers often disagreed** (agreement is in the table header). Category boundaries
  are fuzzy (a wrong column can be a filter, linking or evidence error), so read the shares as
  rough, and note the bootstrap intervals.

Every reviewed row has a one-line reason in
`docs/error_analysis/fewshot_fullschema_spotcheck.csv`; a human can overwrite `review_label` and
`reviewer` and re-run `scripts/error_analysis.py report` to replace the model review.

## Limitations

- **One model, one run each.** Every number comes from a single run of `openai/gpt-oss-120b` on Groq
  (temperature 0, `reasoning_effort: medium`). Hosted inference isn't bit-for-bit deterministic,
  so repeated runs would move numbers slightly. Only the bootstrap CIs (question sampling) quantify
  uncertainty, not run-to-run variance.
- **Original BIRD dev (`dev_20240627`), not the 2025-11-06 cleaned release.** Its known gold-SQL
  noise is part of the measured error. Two gold queries exceed the official timeout and are
  unanswerable for every configuration (see the gold check line).
- **The best configuration was chosen after seeing dev results.** `fewshot_fullschema` was run
  because linking looked harmful; with no separate test split, its EX is an optimistic estimate of
  how the configuration would do on unseen data. The planned stack (`fewshot_full`) is reported
  alongside it.
- **The error analysis was spot-checked by a model, not a human.** A second model's judgement is
  not independent ground truth, and its disagreement with the LLM labeller shows the categories are
  subjective.
- **Linker settings were chosen on `dev_100`**, a subset of dev. Held-out recall is reported
  separately to make any overfitting visible.
- **Self-correction's run was resumed once.** An account spend alert blocked the last questions
  of `selfcorrect_full`; they were re-run at the same commit and model, so the run is still a
  single consistent configuration (decisions D28 and D34 in `docs/decisions.md`).
- **Latency is wall-clock per question, minus client-side rate-limit waits**, measured on a
  shared API with other runs sometimes in flight. Treat it as indicative.

## Reproduce

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,linking]"
python scripts/download_bird.py                 # BIRD dev, SHA-256 verified
python -m bird_agent.data --subset data/subsets/dev_100.json   # sanity check
pytest && ruff check .
git config core.hooksPath .githooks             # lint + tests + README check before each commit

cp .env.example .env                            # add GROQ_API_KEY
python -m bird_agent.run --config configs/baseline.yaml          # resumable; rerun to continue
python -m bird_agent.run --config configs/baseline.yaml --limit 3  # smoke test (own run dir)
python -m bird_agent.run --config configs/baseline_ollama.yaml   # local model, no API key
python scripts/check_gold.py                    # executes every gold query once
python scripts/official_rescore.py baseline_full fewshot_fullschema   # official evaluator check
python scripts/check_fewshot_leakage.py fewshot_fullschema           # per-example leakage check
python scripts/eval_linking.py                  # schema-linking recall sweep (no LLM)
python scripts/compare_runs.py baseline_full schemalink_full selfcorrect_full   # paired tests
python scripts/analyze_linking.py baseline_full schemalink_full schemalink_nodocs_full
python scripts/download_bird.py --split train-questions  # few-shot source (range requests)
python scripts/error_analysis.py label --run fewshot_fullschema  # then: spotcheck, report
python scripts/build_readme.py                  # regenerate the results section
```

Design choices and their reasons are in [decisions.md](decisions.md).
