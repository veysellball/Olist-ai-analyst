# Olist AI Analyst — Evaluated Text-to-SQL & RAG Assistant

![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

> **Can an LLM answer Olist's business questions correctly — and how would we know?**

An LLM-powered AI analyst for Olist e-commerce data that writes and executes **read-only DuckDB SQL** using **RAG-retrieved metric definitions** (Chroma + BM25 baseline), inside **strict guardrails** (SQL parsing, read-only DB, row limits, timeouts), and proves how often it is right with an **automated evaluation harness** (≥30 gold-SQL questions, numeric grounding checks, LLM-as-judge, and MLflow tracking).

---

## What This Project Does

1. **Metric-Grounded Text-to-SQL:** Retrieves business metric definitions and table schemas from `docs/` via RAG so the model uses the exact company definitions (e.g., *on-time delivery*, *Good Orders*) rather than guessing.
2. **Guardrailed Execution:** Validates and executes generated SQL against a read-only DuckDB database with query parsing, row limits, and timeouts — preventing destructive or runaway queries.
3. **Lightweight Agent Loop:** Runs a custom tool-use loop (`run query → read result or error → retry → submit`) built directly on the Anthropic SDK without heavy frameworks.
4. **Rigorous Evaluation Harness:** Measures execution accuracy, numeric grounding, retrieval quality (`recall@k`, `MRR`), refusal behavior on unanswerable/causal questions, cost, and latency across repeated runs in MLflow.
5. **Interactive UI:** A Streamlit app for asking business questions and inspecting the generated SQL, retrieved docs, and results.

---

## Project Structure

```text
Project7_AI_Analyst/
├── data/               # Olist CSVs, DuckDB database, Chroma index (gitignored)
├── docs/               # Knowledge base: table schemas, metric definitions, glossary
├── evals/              # Evaluation dataset (questions, categories, gold SQL, splits)
├── notebooks/          # Step-by-step build, retrieval, baseline, and failure analysis
├── src/                # Core package (db, guardrails, knowledge, retrieval, agent, evaluate)
├── tests/              # Pytest unit tests (no API key or raw data required)
├── app/                # Streamlit UI
└── reports/            # Eval plan, evaluation report, sample outputs
```

---

## Tech Stack

`Python 3.12` · `Anthropic Claude API` · `DuckDB` · `ChromaDB` · `BM25` · `MLflow` · `Streamlit` · `pytest` · `GitHub Actions`
