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
