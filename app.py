from __future__ import annotations

import json
import uuid

import streamlit as st
from langgraph.types import Command

from src.graph import build_graph

st.set_page_config(
    page_title="Talent Market Scout Agent",
    page_icon="🎯",
    layout="wide",
)

# Subtle executive styling
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
    }
    .hero-box h1 { margin: 0; font-size: 1.9rem; color: #ffffff; }
    .hero-box p { margin: 0.35rem 0 0; color: #cbd5e1; font-size: 0.98rem; }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.45rem;
    }
    .badge-high { background: #dcfce7; color: #166534; }
    .badge-medium { background: #fef9c3; color: #854d0e; }
    .badge-low { background: #fee2e2; color: #991b1b; }
    .badge-count { background: #e2e8f0; color: #334155; }
    .skill-pill {
        display: inline-block;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 500;
        margin: 0.2rem 0.25rem 0.2rem 0;
    }
    .insight-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()

# Session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "pending_questions" not in st.session_state:
    st.session_state.pending_questions = []
if "final_result" not in st.session_state:
    st.session_state.final_result = None

# Sidebar: Architecture & Quick Examples
with st.sidebar:
    st.markdown("### Agent Pipeline")
    st.markdown(
        """
        1. **Intake** — Parse & detect ambiguity
        2. **Clarify (HITL)** — `interrupt()` if vague
        3. **Plan Search** — Variants & country code
        4. **Fetch** — Adzuna `@tool` + dedupe (max 2 retries)
        5. **Analyze** — Python stats + batched LLM skills
        6. **Brief** — Validated Pydantic JSON + MD
        """
    )
    st.divider()
    st.markdown("### Try Sample Requests")
    st.caption("Clear (skips pause): `Data Analyst, Bangalore`")
    st.caption("Ambiguous (triggers HITL): `Engineer, Texas`")

# Hero Header
st.markdown(
    """
    <div class="hero-box">
        <h1>🎯 Talent Market Scout Agent</h1>
        <p>Human-in-the-loop LangGraph agent turning hiring requests into evidence-backed talent market briefs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Step 1: Hiring Request Input
with st.form("request_form"):
    col_in, col_btn = st.columns([4, 1])
    with col_in:
        raw_request = st.text_input(
            "Hiring Request",
            placeholder="e.g., Data Analyst, Bangalore  or  Engineer, Texas",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Scout Market", type="primary", use_container_width=True)

if submitted and raw_request.strip():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.pending_questions = []
    st.session_state.final_result = None

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.spinner("Evaluating request and scouting live job postings..."):
        res = graph.invoke({"raw_request": raw_request.strip()}, config=config)

    if "__interrupt__" in res and res["__interrupt__"]:
        st.session_state.pending_questions = res["__interrupt__"][0].value.get("questions", [])
    else:
        st.session_state.final_result = res

# Step 2: Human-in-the-Loop Clarification Card
if st.session_state.pending_questions:
    st.info("**Human-in-the-Loop Pause:** The request is broad. Answer below to resume on the same LangGraph thread.")
    with st.form("clarify_form"):
        answers = []
        for idx, q in enumerate(st.session_state.pending_questions, start=1):
            ans = st.text_input(f"{idx}. {q}", key=f"q_{idx}")
            answers.append(ans)
        resumed = st.form_submit_button("Resume Agent", type="primary")

    if resumed:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.spinner("Resuming graph, fetching postings, and compiling brief..."):
            res = graph.invoke(Command(resume=answers), config=config)
        st.session_state.pending_questions = []
        st.session_state.final_result = res
        st.rerun()

# Step 3: Executive Market Brief Dashboard
if st.session_state.final_result:
    result = st.session_state.final_result
    brief = result.get("market_brief", {})
    md_brief = result.get("markdown_brief", "")
    comp = result.get("comp_stats", {})
    demand = comp.get("demand", {})

    role = brief.get("role", result.get("role", "Role"))
    location = brief.get("location", result.get("location", "Location"))
    outlook = brief.get("hiring_outlook", {})
    rec = brief.get("recommendations", {})
    notes = brief.get("run_notes", {})

    st.subheader(f"{role} — {location}")

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Postings Analyzed", demand.get("analyzed_count", notes.get("postings_analyzed", 0)))
    k2.metric("Posted (Last 7 Days)", demand.get("posted_last_7_days", 0))
    median_pay = comp.get("median")
    currency = comp.get("currency", "USD")
    k3.metric(
        "Disclosed Median Pay",
        f"{currency} {median_pay:,.0f}" if median_pay else "Not disclosed",
    )
    k4.metric("Pay Disclosure Rate", f"{comp.get('disclosure_rate_pct', 0.0)}%")

    # Hiring Outlook Banner
    status = outlook.get("status", "Competitive")
    reason = outlook.get("reason", "")
    if status == "Favourable":
        st.success(f"**Hiring Outlook: {status}** — {reason}")
    elif status == "Hard to fill":
        st.error(f"**Hiring Outlook: {status}** — {reason}")
    else:
        st.warning(f"**Hiring Outlook: {status}** — {reason}")

    # Tabs for Executive Brief, Raw JSON, and Run Trace
    tab_brief, tab_json, tab_trace = st.tabs(["Executive Brief", "Structured JSON", "Run Notes & Trace"])

    with tab_brief:
        st.markdown("#### Executive Summary")
        st.write(brief.get("summary", ""))

        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.markdown("#### Evidence-Backed Insights")
            for ins in brief.get("insights", []):
                conf = ins.get("confidence", "Low")
                badge_cls = f"badge-{conf.lower()}"
                ev = ins.get("evidence_count", 0)
                st.markdown(
                    f"""
                    <div class="insight-card">
                        <span class="badge {badge_cls}">{conf} Confidence</span>
                        <span class="badge badge-count">{ev} postings</span>
                        <div style="margin-top: 0.45rem; color: #1e293b;">{ins.get('finding', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col_right:
            st.markdown("#### Recommendations")
            st.markdown(f"**Suggested Title:** {rec.get('suggested_job_title', 'N/A')}")
            st.markdown(f"**Salary Band:** {rec.get('salary_band', 'N/A')}")
            st.markdown("**Top Skills to Lead With:**")
            skills_html = "".join(
                f'<span class="skill-pill">{s}</span>' for s in rec.get("top_skills", [])
            )
            st.markdown(skills_html or "_None extracted_", unsafe_allow_html=True)

            top_emp = result.get("top_employers", [])
            if top_emp:
                st.markdown("#### Top Hiring Employers")
                for emp in top_emp[:5]:
                    st.markdown(f"- **{emp['company']}** ({emp['count']} postings)")

        st.divider()
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Markdown Brief",
                data=md_brief,
                file_name="market_brief.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download Structured JSON",
                data=json.dumps(brief, indent=2),
                file_name="market_brief.json",
                mime="application/json",
                use_container_width=True,
            )

    with tab_json:
        st.json(brief)

    with tab_trace:
        qs = notes.get("questions_asked", [])
        ans = notes.get("answers_given", [])
        if qs:
            st.markdown("#### Clarifying Q&A")
            for q, a in zip(qs, ans + ["(no answer)"] * max(0, len(qs) - len(ans))):
                st.markdown(f"- **Q:** {q}\n  - **A:** {a}")
        else:
            st.markdown("#### Clarifying Q&A\nNone — request was clear.")

        st.markdown("#### Assumptions & Execution Trace")
        for item in notes.get("assumptions", []):
            st.markdown(f"- {item}")