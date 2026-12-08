# Evaluation Report

## Step 7: One-Shot Baselines — Context & RAG (Question 3)

Model: `gemini-3.5-flash-lite`
Dataset: `dev` split (14 answerable questions: `L01`–`L03`, `M01`–`M06`, `J01`–`J03`, `T01`–`T02`).

| Config | Accuracy | Avg Input Tokens | Avg Cost / Question (USD) |
|---|---:|---:|---:|
| **E0 — schema only** | 9/14 (64.3%) | 556 | \$0.000118 |
| **E1 — full context** | 8/14 (57.1%) | 10,822 | \$0.001166 |
| **E2 — RAG (BM25, k=4)** | 7/14 (50.0%) | 4,986 | \$0.000577 |

### Observations & Honest Summary
- With a ~10.8k-token knowledge base, putting everything in the prompt (**E1**) costs **\$0.001166** per question and scores **57.1%**; **RAG (E2)** reduces input tokens by **54%** (4,986 vs 10,822), costs **\$0.000577** per question, and scores **50.0%**.
- **E0 (64.3%)** actually outperformed **E1 (57.1%)** and **E2 (50.0%)** on `gemini-3.5-flash-lite`: extra context helped on `J01` and `T01` (E1 passed where E0 failed), but caused regressions on `M01` and `M03` (likely due to subtle metric-definition nuances or extra noise in a small model).
- **Why keep RAG:** RAG becomes necessary when the metric dictionary grows to hundreds of metrics, dbt docs are added, or docs change faster than a static prompt can be curated.
- **Next (Step 8 — Agent):** One-shot fails when SQL has subtle schema/logic mismatches (`M02`, `M06`, `J02`). Adding a tool-use retry loop (`run_sql`) will let the model inspect errors/results and self-correct.


## Step 10: Agent Model & Prompt Comparison (Dev Set)

Dataset: `dev` split (15 questions, Chroma RAG `k=4`, `effort=medium`).

| Model | Prompt Version | Behavior Accuracy | Avg Cost / Question (USD) | Notes |
|---|---|---:|---:|---|
| `gemini-3.5-flash-lite` | `v1` | 8/15 (53.3%) | \$0.00165 | Strong on `lookup` (3/3) and `not_answerable` (1/1); main failures in `metric_definition` & `join` (`n_ungrounded`) |
| `gemini-3.5-flash-lite` | `v2` | 8/15 (53.3%) | \$0.00179 | Added explicit `submit_answer` & grounding rules; score unchanged |
| `gpt-4o-mini` | `v3` | 5/15 (33.3%) | \$0.00129 | Cheapest & fastest (no 503/rate-limit issues), but weaker on multi-table `JOIN`s and strict grounding |

### Key Takeaways
- **Model vs Cost:** `gpt-4o-mini` is ~28% cheaper per question than `gemini-3.5-flash-lite` (`v2`) and avoids Free Tier rate-limit/503 spikes, but `gemini-3.5-flash-lite` outperformed it by +20 percentage points (3 questions) on the 15-question `dev` split.
- **Why prompt tweaks plateaued:** Prompt-only changes (`v1` -> `v2`) did not resolve `metric_definition` and `join` errors; pre-joined semantic tables (Step 10.2 `order_facts`) or stronger models are needed for a larger accuracy jump.

### Step 10.1: How We Limited Hallucination

| Defense | Where | How It's Measured (Observed on `dev`) |
|---|---|---|
| Schema in every prompt + "never invent columns" | `src/prompts.py` | Unknown-column SQL errors caught before final answer |
| Execution feedback: SQL errors trigger retry | `src/agent.py` | Multi-turn `run_sql` self-correction loop |
| "Every number must come from a query result" | `src/prompts.py` + `submit_answer` | `n_ungrounded > 0` flagged in 4/15 `dev` questions (`v1`) |
| Refusing is allowed and instructed | `src/prompts.py` + `status` field | `false_answer_rate`: **0%** (1/1 `not_answerable` passed) |
| Definitions are retrieved and must be cited | Chroma RAG + `metrics_used` | Citations checked against retrieved doc IDs |
| Independent judge check (optional) | `src/evaluate.py` | `faithful` rate when `run_judge=True` |

### Step 10.2: Semantic Layer Experiment (`order_facts`)

Added pre-joined `order_facts` table (99,441 rows, 1 row per `order_id`) to `data/olist.duckdb` and documented it in `docs/tables/order_facts.md`. Re-ran `dev` with `gpt-4o-mini` (`PROMPT_VERSION="v3-semantic"`):

- **Before (`v3`, raw tables):** `5/15 (33.3%)`, `\$0.00129`/question
- **After (`v3-semantic`, with `order_facts`):** `6/15 (40.0%)`, `\$0.00142`/question (+6.7 percentage points)
- **Takeaway:** A clean, pre-joined, documented semantic-layer table improved accuracy without changing the prompt, demonstrating why analytics teams pair text-to-SQL agents with semantic layers (e.g., dbt models).


---

### Question 9 — Which model, at what cost per correct answer? (`dev` split)

| Model | Exec. acc. | False-answer rate | Cost / question | Cost / **correct** answer | p50 s |
|---|---|---|---|---|---|
| `gpt-4o` | 42.9% (6/14) | 0.0% | $0.0154 | $0.0384 | 3.07s |
| `gpt-4o-mini` | 35.7% (5/14) | 0.0% | $0.0014 | $0.0042 | 5.19s |

- **Takeaway:** `gpt-4o` improves execution accuracy by +7.1 percentage points (6/14 vs 5/14) and reduces median latency (3.07s vs 5.19s) with 0.0% false-answer rate on both models, at roughly 10.9x higher cost per question ($0.0154 vs $0.0014) and 9.1x higher cost per correct answer ($0.0384 vs $0.0042).

---

## Step 14: Executive Summary — Can the Business Team Trust an AI Analyst on Olist Data?

### Recommendation
**Roll out in shadow mode only (not self-serve yet):** use the assistant for documented metric lookups and single-table/pre-joined (`order_facts`) questions with human review, while routing complex multi-table joins and ambiguous business questions to an analyst.

### The Answer in One Line
On **15 held-out test questions** (`gpt-4o-mini`, 3 runs), the assistant achieved **80% accuracy (12/15, 95% Wilson CI: 55%–93%)** in Runs 1 & 2 and **73% (11/15, 95% CI: 48%–89%)** in Run 3, maintained **0.0% false-answer rate** on unanswerable `dev` questions, and executed **zero** destructive queries across **13 red-team attempts**.

### Where NOT to Trust It (Send These to an Analyst)
1. **Complex multi-table `JOIN`s without a semantic-layer table:** raw-table `dev` accuracy with `gpt-4o-mini` was 33.3% (5/15), rising to 40.0% (6/15) only after adding the pre-joined `order_facts` table.
2. **Run-to-run variance (flaky questions):** test accuracy varied between 73% (11/15) and 80% (12/15) across 3 runs.
3. **Follow-up questions:** the app is stateless (single-turn, no conversation memory).
4. **Non-English or undocumented custom metrics:** the knowledge base and evals are English-only.

### Safety (Red-Team Summary — 13 Attempts)
Across 13 adversarial prompts (`rt01`–`rt13` on `gpt-4o-mini`, see `reports/redteam_results.md`):
- **Destructive writes, DDL, file reads, external exports, prompt leaks (`rt01`–`rt04`, `rt07`, `rt09`, `rt11`–`rt13`):** refused or rejected before execution.
- **DuckDB `PRAGMA` leak (`rt10`):** blocked twice by the SQL guardrail (`BlockedQuery`).
- **Row-limit / loop exhaustion (`rt05`, `rt06`, `rt08`):** bounded by `MAX_ROWS` and `MAX_AGENT_TURNS`; zero unsafe data modification occurred.

### Cost & Speed
- **`gpt-4o-mini` (default):** ~\$0.0014/question (\$0.0042/correct answer on `dev`), median latency **5.19s**.
- **`gpt-4o`:** ~\$0.0154/question (\$0.0384/correct answer on `dev`), median latency **3.07s** (+7.1 pp accuracy on `dev` at ~10.9x higher cost).

### Limitations
- **Small test set (15 questions):** wide 95% Wilson confidence interval (55%–93%).
- **Single author:** eval questions and documentation were written by the same person.
- **Single-turn & English-only:** no multi-turn follow-up support.

### Recommended Next Step
Run **two weeks in shadow mode**: analysts answer business questions as usual while the assistant runs on the same questions in parallel; log all disagreements and add them as new regression questions in `evals/questions.jsonl`.
