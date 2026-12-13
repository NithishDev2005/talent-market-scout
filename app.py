from __future__ import annotations

import json
import uuid

import streamlit as st
from langgraph.types import Command

from src.graph import build_graph

st.set_page_config(page_title="Talent Market Scout Agent", layout="centered")
st.title("Talent Market Scout Agent")
st.caption("Human-in-the-loop LangGraph agent turning hiring requests into evidence-backed market briefs.")


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()

# Initialize session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "pending_questions" not in st.session_state:
    st.session_state.pending_questions = []
if "final_result" not in st.session_state:
    st.session_state.final_result = None

# Step 1: Initial Hiring Request Form
with st.form("request_form"):
    raw_request = st.text_input(
        "Hiring Request",
        placeholder="e.g., Data Analyst, Bangalore  OR  Engineer, Texas",
    )
    submitted = st.form_submit_button("Scout Talent Market")

if submitted and raw_request.strip():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.pending_questions = []
    st.session_state.final_result = None

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.spinner("Assessing request and gathering market data..."):
        res = graph.invoke({"raw_request": raw_request.strip()}, config=config)

    if "__interrupt__" in res and res["__interrupt__"]:
        st.session_state.pending_questions = res["__interrupt__"][0].value.get("questions", [])
    else:
        st.session_state.final_result = res

# Step 2: Human-in-the-Loop Clarification Form (shown only when paused)
if st.session_state.pending_questions:
    st.warning("Agent paused — clarification needed before searching:")
    with st.form("clarify_form"):
        answers = []
        for idx, q in enumerate(st.session_state.pending_questions, start=1):
            ans = st.text_input(f"{idx}. {q}", key=f"q_{idx}")
            answers.append(ans)
        resumed = st.form_submit_button("Resume Agent")

    if resumed:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.spinner("Resuming graph, fetching postings, and generating brief..."):
            res = graph.invoke(Command(resume=answers), config=config)
        st.session_state.pending_questions = []
        st.session_state.final_result = res
        st.rerun()

# Step 3: Render Final Brief (Markdown + Downloadable JSON)
if st.session_state.final_result:
    result = st.session_state.final_result
    md_brief = result.get("markdown_brief", "")
    json_brief = result.get("market_brief", {})

    st.divider()
    st.markdown(md_brief)

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download Brief (Markdown)",
            data=md_brief,
            file_name="market_brief.md",
            mime="text/markdown",
        )
    with col2:
        st.download_button(
            "Download Brief (JSON)",
            data=json.dumps(json_brief, indent=2),
            file_name="market_brief.json",
            mime="application/json",
        )