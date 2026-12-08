import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import TOOLS, answer_question
from src.config import DOCS, TOP_K
from src.db import connect_readonly
from src.knowledge import load_chunks
from src.prompts import AGENT_SYSTEM, schema_summary, user_message
from src.retrieval import VectorIndex

load_dotenv()
st.set_page_config(page_title="Olist AI Analyst", page_icon="🔎")


@st.cache_resource
def resources():
    con = connect_readonly()
    chunks = load_chunks(DOCS)
    return (
        con,
        {c.id: c for c in chunks},
        VectorIndex(chunks),
        OpenAI(),
        AGENT_SYSTEM.format(schema=schema_summary(con)),
    )


con, by_id, index, client, system = resources()

st.title("Olist AI Analyst")
st.caption(
    "Answers business questions by writing read-only SQL. "
    "Measured accuracy on a held-out test set: 80% (12/15, 95% CI 55%–93%) — see reports/evaluation_report.md."
)

question = st.chat_input("Ask a business question about Olist")
if question:
    st.chat_message("user").write(question)
    with st.spinner("Querying…"):
        ids = index.search(question, TOP_K)
        r = answer_question(
            client,
            con,
            system,
            user_message(question, [by_id[i] for i in ids]),
            TOOLS,
        )
    with st.chat_message("assistant"):
        st.write(r.answer or f"(no answer — {r.status})")
        for a in r.assumptions:
            st.caption(f"Assumption: {a}")
        ok = [t for t in r.trace if t["ok"]]
        if r.final_sql:
            with st.expander("SQL and result"):
                st.code(r.final_sql, language="sql")
                if ok:
                    st.dataframe(ok[-1]["result"])
        with st.expander("Definitions used"):
            for i in ids:
                st.markdown(f"**{i}**\n\n{by_id[i].text}")
        st.caption(f"{r.status} · {r.turns} steps · ${r.cost:.3f} · {r.seconds:.1f}s · {r.served_by}")
