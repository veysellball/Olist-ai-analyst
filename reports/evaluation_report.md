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
