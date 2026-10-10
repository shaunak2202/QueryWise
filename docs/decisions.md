# Design decisions

Choices made where the brief was ambiguous, with reasons. Newest at the bottom of each section.

## Data

**D1. Dev set version: original `dev.zip` (`dev_20240627`), not the 2025-11-06 cleaned dev.**
bird-bench.github.io (checked 2026-09-25) links `https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip`
(SHA-256 `cdd6d19f…a630`, pinned in `scripts/download_bird.py`) and also a cleaned
`birdsql/bird_sql_dev_20251106` on Hugging Face (questions only; same databases). I use the
original because it is the file the official site offers as the download, it ships with the
databases, and most published BIRD dev numbers were measured on it. Consequence: some gold SQL is
known to be noisy, which is why the error analysis has a "gold SQL ambiguous or arguably wrong"
category. Evaluating on the cleaned version is a possible later addition (the loader's `SPLITS` table
is the only place that would change).

**D2. `dev_tied_append.json` is ignored.** It holds 42 extra records whose `question_id`s repeat
ids in `dev.json` (alternative formulations). They are not part of the standard 1534-question dev set.

**D3. Subset = 100 questions, proportional stratification by difficulty, seed 0.**
Dev tiers are 925 / 464 / 145 (simple / moderate / challenging). Proportional allocation with
largest-remainder rounding gives 60 / 30 / 10, so subset accuracy estimates full-set accuracy
without reweighting. (Equal allocation would give more challenging examples but would bias the headline
number.) Ids live in `data/subsets/dev_100.json`. Caveat: with n=10 challenging questions, per-tier
subset numbers are very noisy; per-tier claims are only made from full-dev runs.

**D4. `--limit N` takes the first N questions in file order.** It's a smoke-test flag, not a
sample: dev.json is grouped by database, so `--limit 100` covers only `california_schools`. Use
`--subset data/subsets/dev_100.json` for iteration numbers.

**D5. BIRD data is not committed.** It is ~1.4 GB unpacked and redistributed by its authors;
`scripts/download_bird.py` fetches and verifies it.

## Evaluation

**D6. The official evaluator is vendored, unchanged, in `third_party/bird_eval/evaluation.py`**
(from `AlibabaResearch/DAMO-ConvAI/bird/llm/src/evaluation.py`, MIT licence). Its rule:
execute predicted and gold SQL on the same SQLite DB, correct iff
`set(predicted_rows) == set(gold_rows)`, with a 30 s default timeout (`func_timeout`) around the
pair; any error or timeout counts as incorrect. Our scorer is tested against the vendored
`execute_model` function directly.

**D7. No GitHub remote; lint + tests run in a local pre-commit hook instead of CI.** Per the
project owner, the repo stays local. `.githooks/pre-commit` (enabled with
`git config core.hooksPath .githooks`) runs `ruff check`, `ruff format --check` and `pytest` with
`GROQ_API_KEY` blanked so no test can reach a real API.

**D8. Our executor opens databases read-only; the official evaluator does not.** The official
`execute_sql` uses a plain `sqlite3.connect(db_path)`, so a generated `DROP`/`DELETE`/`UPDATE`
would really modify the benchmark database (demonstrated in
`tests/test_scorer.py::test_official_evaluator_can_mutate_db_but_ours_cannot`). We use
`mode=ro`, so such a statement errors and scores 0. The only case where scores could differ is a
data-modifying prediction for a question whose gold result is empty, where the official script
would compare `[] == []` and score 1. Scoring such an answer 0 is the intended outcome.

**D9. Scoring semantics match the official script.** Pred runs first, then gold, under one shared
timeout budget (30 s); correct iff `set(pred_rows) == set(gold_rows)`; any error, including a
UTF-8 decode error under sqlite3's default strict text decoding, scores 0. Only the timeout
*mechanism* differs (SQLite progress handler instead of `func_timeout` killing a thread).
Agreement is tested on synthetic edge cases and on 40 real dev questions × 3 predictions each.

**D10. Zero-shot prompt.** A chat version of BIRD's own baseline prompt: raw `CREATE TABLE`
statements from `sqlite_master` (no sample rows), the evidence line, the question, and the
instruction "Return only the columns the question asks for", added because BIRD's EX compares
whole rows, so extra columns score 0. The model must answer in a ```sql block; `extract_sql`
takes the last block.

**D11. Model: `openai/gpt-oss-120b` on Groq, temperature 0, `reasoning_effort: medium`.**
It is a reasoning model, and reasoning tokens are billed as output tokens; both are logged.
Temperature 0 does not guarantee determinism on hosted inference, so a repeat run can differ
slightly. This is listed as a limitation.

**D12. Latency excludes client-side rate-limit sleeps.** Free-tier throttling reflects our API
quota, not the agent. Time spent sleeping is logged per attempt (`rate_limit_wait_s`) and
subtracted.

**D13. LLM failures count as incorrect.** A question whose model call fails permanently is
recorded with `status: llm_error` and `correct: false`. It stays in the denominator, and
`--retry-errors` can re-run it. A daily-quota 429 is different: the runner stops without
recording anything for the question, so it is simply resumed later.

**D14. Two dev gold queries exceed the official 30 s timeout on this machine** (`results/_gold_check/`):
q518 (card_games, 42 s) and q701 (codebase_community, 234 s, measured without any timeout). Under
the official metric they score 0 for every system here, so the full-dev ceiling is 1532/1534. We
keep the official 30 s timeout rather than raising it, and neither question is in `dev_100`.

## Running

**D15. Full-dev runs are planned from measured subset runs.** `scripts/estimate_full_run.py` reads
a run's `metrics.json` and writes `full_run_estimate.json` beside it. Every configuration gets
its own estimate, because schema linking and self-correction change tokens and calls per
question. Groq Developer-tier limits are not published, so option (b) reports cost
(measured tokens × list price) and the unthrottled sequential time, plus the tokens/minute that
pace requires.

**D16. Ollama does not report reasoning tokens separately.** For `gpt-oss:20b` via Ollama's
OpenAI-compatible endpoint, `completion_tokens_details` is absent, so `reasoning_tokens` is logged
as 0. Its completion counts appear to include the thinking tokens, but that is not verified.

**D17. `--limit` / `--subset` overrides get their own run directory** (`<run_name>__limit3`,
etc.) unless `--run-name` is given, so a smoke test can never share `results/<run_name>/` with
the real run. The runner also refuses to resume a directory whose saved config differs.

## Schema linking (Phase 2)

**D18. Linker settings are chosen on `dev_100` only, before any accuracy run.** `top_k=20` with all
signals (embedding + name mentions + value matches + keys) was fixed from the recall sweep in
`results/linking_eval/linking_sweep.json`. On dev_100 it keeps every gold table for 99% of
questions and every gold column for 94%, while keeping about half the columns. The remaining 1434 dev
questions act as a held-out check on that choice, and both are reported. The one heuristic added
after looking at misses (undeclared join keys: id-like column names shared by two kept tables) was
motivated by dev_100 misses (q1299, q1302), not by held-out ones.

**D19. Recall is measured against columns referenced by gold SQL**, extracted with sqlglot scope
analysis (`bird_agent.sql_items`). All 1534 gold queries parse. The metric is strict: e.g. gold
`COUNT(School)` counts `schools.School` as needed although `COUNT(*)` would be equivalent, so
recall is a lower bound on what linking actually needs to keep.

**D20. The linking ablation is a 2×2 on dev_100**: {full schema, linked schema} × {no docs, BIRD
descriptions + sample values}, all in the same synthesised "annotated" CREATE TABLE format. The
"annotated, no docs" run is the format control against the raw-DDL baseline. "Linked, no docs"
still shows matched stored values, since value matching is part of linking.

**D21. Embeddings: `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU).** It's small, local and
free. No alternative embedders were compared.

**D22. The first ~5 minutes of `baseline_full` overlapped with the CPU-heavy linking sweep.** The
two ran concurrently for about the first 250 questions. Latency is dominated by the API call, so
the effect should be small, but those questions' latencies may be slightly inflated.

**D23. The `git_dirty` flag covers code only, not `results/`.** An early version checked the whole
tree. After partial files of the in-progress `baseline_full` run were committed, every append to
them marked other runs started meanwhile as dirty. `git_state()` now excludes `results/`. The
one ablation run recorded under the old check (`annotated_plain_dev100`, code at a clean commit)
was deleted and rerun rather than edited. Results of a run are committed only once it is complete.

## Self-correction (Phase 3)

**D24. Triggers come from the agent's own execution, never from gold:** SQL error, timeout (30 s),
empty result, or a result whose values are all NULL. Feedback is sent as a follow-up turn in the
same conversation (the previous answer stays in context) and quotes the SQL plus the error or
observation. The model is told it may repeat the query if it is confident. If it does, the loop
stops early.

**D25. The submitted answer is the last attempt with no trigger.** If every attempt triggered, it
is the last attempt that executed (an empty result beats an error), otherwise the last attempt.

**D26. Fixed / broken are measured against the first attempt of the same run**, scored separately
after the agent finishes. Comparing with a separate no-correction run would mix in run-to-run
sampling noise; the first attempt is the exact counterfactual. Empty-result retries can *break*
correct answers whose gold result really is empty; `scripts/check_gold.py` found 0 such gold
queries in dev, so this risk is small on BIRD dev.

**D27. Self-correction is stacked on the pre-registered "+ schema linking" configuration**
(linked schema + docs), even though linking's gain was not significant on dev_100. The results
table is cumulative by design, and the fixed/broken counts isolate the effect of correction
within the run anyway.

**D28. Account spend blocks now stop a run instead of failing questions.** During `selfcorrect_full`,
Groq returned HTTP 400 `spend_limit_reached` (an org-level spend alert) for the last 31
questions. The runner then treated this as a per-question error and recorded 31 `llm_error`
predictions, which count as incorrect. Account-level blocks (`spend_limit_reached`,
`insufficient_quota`, HTTP 402) now raise `RateLimitExhausted`, so the run stops and can be resumed.
The 31 affected questions (q1497–q1533) remain in `results/selfcorrect_full/` as `llm_error` until
they are re-run with `--retry-errors` at the run's original commit.

## Few-shot retrieval (Phase 4)

**D29. Train questions are fetched without the 8.9 GB archive.** `scripts/download_bird.py --split
train-questions` reads only `train.json`, `train_gold.sql` and `train_tables.json` from the remote
`train.zip` using HTTP range requests, and verifies pinned SHA-256s. Train has 9428 questions over 69
databases, with no database and no exact-question overlap with dev.

**D30. Leakage guard.** `FewShotRetriever` refuses to build if any train example shares a database or
a (case/space-normalised) question with the *whole* evaluation split, and a test runs this check on
the real train/dev files. Examples are labelled in the prompt as coming from other databases. They
are retrieved by embedding similarity of question + evidence (`bge-small-en-v1.5`); exact duplicate
train questions are dropped. k=3 was chosen a priori, not tuned.

## Error analysis (Phase 5)

**D31. LLM pre-labels, human spot-checks.** `scripts/error_analysis.py label` asks an LLM (the run's
own model by default; recorded per label) to put each failure into exactly one of the seven brief
categories. It sees the question, evidence, gold and predicted SQL, the first rows of both results,
and which gold columns linking missed. `spotcheck` writes a CSV sample, proportional by category with
at least 3 per category. `report` computes category counts, the share checked by a human, and
human–LLM agreement. The labeller may see gold because labelling happens after scoring and never
feeds predictions.

**D32. Labelling cost is recorded; the first labelling pass is an estimate.** Every label now stores
the labelling call's prompt, completion and reasoning tokens, and `cost.json` totals them at the
run's configured prices (the same formula as run metrics). The 670 `selfcorrect_full` labels were
written before this and have no usage. `calibrate-cost` re-sent 20 randomly sampled cases (seed 0)
to the same model without changing any label, and scaled prompt tokens by each case's prompt length
and completion tokens by the sample mean. That figure is stored under `estimated`
(`is_estimate: true`), never added to `measured`.

## Housekeeping

**D33. The committed per-question linking files were stale, not nondeterministic.** Commit
`e2f3dfc` reran the recall sweep but committed only `linking_sweep.json`, leaving the rewritten
`per_question_k{5,10,15,30}_all.jsonl` uncommitted. The committed copies dated from `af40732`,
before the value-matching fix `feb964d`. Two k=5 runs of the `e2f3dfc` linker (cold and warm cache)
were byte-identical to each other and to the uncommitted files, and those files reproduce every
summary in `linking_sweep.json`, so the uncommitted files were committed. No published number
changed: the README table came from `linking_sweep.json`, and linked EX runs used post-`feb964d`
code. `build_readme.py` now computes the recall table from the per-question files and flags any
disagreement with the sweep's summaries.

**D34. `selfcorrect_full` resumed at its original commit; metrics recomputed with current code.**
The 31 questions blocked by the spend alert (D28) were rerun with `--retry-errors` at `a7ca6f6`,
so `env.json` stays consistent (one commit, one model). That commit's runner also rewrote
`metrics.json` without the first-attempt block added in `6d50852`; metrics are derived only from
`predictions.jsonl`, so they were recomputed with current code (`recompute_metrics`), leaving
predictions untouched.

**D35. The few-shot leakage guard's result is recorded; README row contents are generated.** The
guard (D30) always ran before the first question and aborted on any overlap, but its result was
not written anywhere, so a finished run implied a pass without showing one. The runner now builds
the retriever before writing `env.json` and records the guard's counts, overlaps and the train
file's SHA-256 in each session (`fewshot_leakage_check`). `fewshot_dev100` and `fewshot_full`
predate this; `scripts/check_fewshot_leakage.py` re-ran the guard for them and checked every
example they put in a prompt against dev (none from a dev database or matching a dev question; all
found in the pinned train file), written to their `leakage_check.json` with `post_hoc: true`.
Their `env.json` files were not edited. README row labels ("+ self-correction", ...) implied a
chain that ablation rows interrupted; each row now states what its run contains, generated from
its recorded `config.yaml`.

**D36. The error analysis describes the final system and is spot-checked by a named model.** It
was moved from `selfcorrect_full` to `fewshot_fullschema`, the best configuration, so the failure
breakdown describes the system the README headlines (the `selfcorrect_full` labels stay
committed). The spot-check sheet's reviewer columns are now `review_label` / `review_note` /
`reviewer`, and `report` refuses a label without a reviewer. This supersedes D31's "human
spot-checks": the 63-row sample was reviewed by Claude (`claude-opus-5-5`), recorded as a model
review, and the README says so. Three uncertain rows were settled by querying the data (q1011,
q1277, q1432). Because the sample is stratified by LLM label, `report` re-weights the reviewed
labels to all failures and gives a bootstrap CI that resamples within strata. Replacing the
reviewer columns with a human's labels and re-running `report` updates every generated number.

**D37. The headline configuration was chosen on dev.** `fewshot_fullschema` was added after
`fewshot_full` showed linking hurting. BIRD's test set is hidden, and dev is the only labelled
evaluation set here, so its EX is an optimistic estimate. The pre-planned stack (`fewshot_full`)
stays in the table, and the README states the selection.

**D38. Every full-dev run is re-scored with the official evaluator.** `scripts/official_rescore.py`
calls the vendored `evaluation.py` unchanged on each run's final SQL, on a temporary copy of the
databases (the official code opens them read-write), using the `fork` start method (macOS's
default `spawn` made the official pool impractically slow). All 8 full-dev runs reproduce their
per-question scores exactly. One `baseline_full` question (q1526) first disagreed: its predicted +
gold SQL take about 23 s together, and under 8-way parallel load they exceeded the official 30 s
budget. Re-run alone, it scores correct, matching the run. The script therefore re-runs any
disagreement alone and keeps both lists. This checks that `bird_agent.scorer` matches the
official logic. It does not cover run-to-run model variance.
