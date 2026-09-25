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
