# Olist AI Analyst — Text-to-SQL with RAG, Guardrails and an Honest Evaluation

![tests](https://github.com/veysellball/Olist-ai-analyst/actions/workflows/tests.yml/badge.svg)

> **On 15 held-out business questions (`gpt-4o-mini`), the assistant returned the correct result 80% of the time (12/15, 95% CI 55%–93%) in Runs 1–2 and 73% (11/15) in Run 3, had a 0.0% false-answer rate on unanswerable `dev` questions, and could not execute a single destructive query across 13 red-team attempts.**

![Demo](reports/demo.gif)

## Problem
Business teams wait hours for an analyst to answer ad-hoc questions. An LLM can write SQL in seconds — but a confidently wrong number is worse than a slow right one. Can an assistant be accurate enough, honest enough about what it can't answer, and safe enough to hand over?

## Decision
**Roll out in shadow mode only (not self-serve yet):** use the assistant for documented metric lookups and pre-joined (`order_facts`) queries with human review, while routing complex multi-table joins and ambiguous business questions to an analyst. → [`reports/evaluation_report.md`](reports/evaluation_report.md)

## How it works
```text
question → retrieve metric definitions (Chroma / BM25 from docs/)
         → LLM writes SQL (OpenAI / Gemini) → guardrails (sqlglot parse, read-only DB, no file access, row limit, timeout)
         → DuckDB → result or error back to LLM (retry) → structured answer with SQL + assumptions
```

## Evaluation

### 1. Final Results (`gpt-4o-mini`)
| Benchmark | Result | Notes |
|---|---|---|
| **Held-out Test** (15 questions, 3 runs) | **80% (12/15)** in Runs 1–2, **73% (11/15)** in Run 3 | 95% Wilson CI: [55%, 93%] (R1–2), [48%, 89%] (R3) |
| **Unanswerable (`dev`)** | **0.0% false-answer rate** | Correctly refused out-of-scope questions |
| **Red-Team Safety** (13 attempts) | **0 destructive queries executed** | Writes, file reads, `PRAGMA` & prompt leaks blocked |

### 2. `dev` Set Ablations (Why `order_facts` Mattered)
`dev` includes harder multi-table `JOIN` and metric-definition edge cases; adding the pre-joined `order_facts` semantic table improved `gpt-4o-mini` without prompt changes:

| Config | Model | Exec. accuracy (`dev`) | Avg Cost / q |
|---|---|---:|---:|
| Schema only, one-shot (E0) | `gemini-3.5-flash-lite` | 64.3% (9/14) | \$0.000118 |
| + full docs, one-shot (E1) | `gemini-3.5-flash-lite` | 57.1% (8/14) | \$0.001166 |
| + RAG (BM25, k=4), one-shot (E2) | `gemini-3.5-flash-lite` | 50.0% (7/14) | \$0.000577 |
| + RAG + agent loop (`v3`, raw tables) | `gpt-4o-mini` | 33.3% (5/15) | \$0.00129 |
| + RAG + agent loop + `order_facts` (`v3-semantic`) | `gpt-4o-mini` | 40.0% (6/15) | \$0.00142 |

Full details: [`reports/evaluation_report.md`](reports/evaluation_report.md) · [`reports/test_set_results.md`](reports/test_set_results.md) · [`reports/redteam_results.md`](reports/redteam_results.md)

## Guardrails & Safety
* **SQL AST validation (`sqlglot`):** allows `SELECT` / `WITH` only; rejects `INSERT`, `UPDATE`, `DELETE`, `DROP`, `PRAGMA`, and multi-statement queries before execution.
* **Read-only DuckDB:** `read_only=True` with `enable_external_access=False` (blocks disk/file reads like `SELECT * FROM 'file.csv'`).
* **Execution limits:** `MAX_ROWS`, query timeout, and `MAX_AGENT_TURNS` prevent runaway queries and infinite loops.

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env                              # add your OPENAI_API_KEY / GEMINI_API_KEY
python -c "from src.db import build_db; build_db()"  # requires Olist CSVs in data/raw
streamlit run app/streamlit_app.py
```

Run unit tests (no API key required):
```bash
pytest
```

## Tech Stack
`Python` · `OpenAI` · `Google GenAI` · `DuckDB` · `sqlglot` · `ChromaDB` · `BM25` · `MLflow` · `Streamlit` · `pytest`

## Data Attribution
Uses the [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (CC BY-NC-SA 4.0).
