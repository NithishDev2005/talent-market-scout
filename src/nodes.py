from __future__ import annotations

import os
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.analysis import (
    compute_compensation_stats,
    compute_demand_stats,
    extract_skills_in_batches,
    render_brief_markdown,
)
from src.state import AgentState, MarketBrief, SearchPlan
from src.tools import search_adzuna_jobs

load_dotenv()

MIN_POSTINGS_THRESHOLD = 10
MAX_RETRIES = 2


def get_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    model_name = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    return ChatGoogleGenerativeAI(model=model_name)


# --- Internal Structured Output Schema for Step 1 Intake ---

class IntakeAssessment(BaseModel):
    role: str = Field(description="Extracted role or job title, or raw ambiguous term if unclear")
    location: str = Field(description="Extracted city, state, or country, or empty string if missing")
    seniority: Optional[str] = Field(default=None, description="e.g., Junior, Mid, Senior, Lead, or None")
    work_mode: Optional[str] = Field(default=None, description="Remote, Hybrid, On-site, or None")
    currency: Optional[str] = Field(default=None, description="Explicit currency if mentioned, else None")
    needs_clarification: bool = Field(
        description="True ONLY if role is too broad (e.g. 'Engineer', 'Manager') or location is missing/too broad (e.g. a whole large state like 'Texas' without clarifying city vs statewide)."
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 concise, targeted questions if needs_clarification is True; empty list otherwise.",
    )
    reason: str = Field(description="Brief justification for why clarification is or isn't needed")


# --- Node 1: Intake & Ambiguity Assessment ---

def intake_node(state: AgentState) -> dict[str, Any]:
    raw_request = state.get("raw_request", "").strip()
    llm = get_llm().with_structured_output(IntakeAssessment, method="json_schema")

    prompt = [
        SystemMessage(
            content=(
                "You are a Talent Market Scout intake analyst. Parse the user's hiring request.\n"
                "Rules for needs_clarification:\n"
                "- Set needs_clarification=False when both a specific role (e.g., 'Data Analyst', "
                "'Senior Backend Engineer') AND a clear city/market (e.g., 'Bangalore', 'Austin, TX') are given.\n"
                "- Set needs_clarification=True when the role is generic (e.g., 'Engineer', 'Developer', 'Manager') "
                "OR the location is missing or overly broad (e.g., 'Texas', 'USA', 'India' without specifying city/remote).\n"
                "- If True, ask 1 to 3 short, high-impact questions (e.g., specialization, city vs statewide, seniority)."
            )
        ),
        HumanMessage(content=f"Hiring request: {raw_request}"),
    ]

    assessment: IntakeAssessment = llm.invoke(prompt)
    return {
        "role": assessment.role,
        "location": assessment.location,
        "seniority": assessment.seniority,
        "work_mode": assessment.work_mode,
        "currency": assessment.currency,
        "needs_clarification": assessment.needs_clarification,
        "clarifying_questions": assessment.clarifying_questions[:3],
        "clarification_answers": [],
        "retry_count": 0,
        "postings": [],
        "total_available": 0,
        "assumptions": [f"Intake assessment: {assessment.reason}"],
    }


# --- Node 2: Human-in-the-Loop Pause ---

def clarify_node(state: AgentState) -> dict[str, Any]:
    """
    Pauses graph execution via interrupt() and resumes with Command(resume=...).
    Kept minimal so re-execution on resume never repeats LLM calls.
    """
    questions = state.get("clarifying_questions", [])
    user_reply = interrupt({"questions": questions})

    answers = user_reply if isinstance(user_reply, list) else [str(user_reply)]
    cleaned_answers = [str(a).strip() for a in answers if str(a).strip()]

    note = (
        f"User answered clarifying questions: {' | '.join(cleaned_answers)}"
        if cleaned_answers
        else "User provided empty/vague clarification; proceeding with best-effort assumptions."
    )
    return {
        "clarification_answers": cleaned_answers,
        "needs_clarification": False,
        "assumptions": [note],
    }


# --- Node 3: Plan (or Broaden) the Search ---

def plan_search_node(state: AgentState) -> dict[str, Any]:
    retry_count = state.get("retry_count", 0)
    prev_plan = state.get("search_plan")
    current_count = len(state.get("postings", []))

    llm = get_llm().with_structured_output(SearchPlan, method="json_schema")

    qa_pairs = ""
    questions = state.get("clarifying_questions", [])
    answers = state.get("clarification_answers", [])
    if questions and answers:
        qa_pairs = "\n".join(
            f"Q: {q}\nA: {a}" for q, a in zip(questions, answers)
        )

    broadening_instructions = ""
    if retry_count > 0 and prev_plan:
        broadening_instructions = (
            f"\nTHIS IS BROADENING RETRY #{retry_count} OF {MAX_RETRIES}. "
            f"The previous plan ({prev_plan}) only yielded {current_count} unique postings. "
            "Broaden the search now: use more common/adjacent job title variants, widen the location "
            "(e.g., metro area, state, or empty location for country-wide), and/or increase max_days_old (e.g., 60 or 90)."
        )

    prompt = [
        SystemMessage(
            content=(
                "You are a recruitment search strategist. Build a SearchPlan for the Adzuna Jobs API.\n"
                "Supported Adzuna 2-letter country codes: in, us, gb, ca, au, de, fr, nl, sg.\n"
                "Provide 2 concise title_variants (most relevant first) and a clean location string "
                "(e.g., 'Bangalore' with country_code='in', or 'Austin, Texas' with country_code='us')."
                f"{broadening_instructions}"
            )
        ),
        HumanMessage(
            content=(
                f"Raw request: {state.get('raw_request')}\n"
                f"Parsed role: {state.get('role')} | Location: {state.get('location')}\n"
                f"Seniority: {state.get('seniority')} | Work mode: {state.get('work_mode')}\n"
                f"Clarifications:\n{qa_pairs or 'None'}"
            )
        ),
    ]

    plan: SearchPlan = llm.invoke(prompt)
    plan_dict = plan.model_dump()

    updated_role = plan.title_variants[0] if plan.title_variants else state.get("role", "")
    updated_location = plan.location or state.get("location", "")

    return {
        "role": updated_role,
        "location": updated_location,
        "search_plan": plan_dict,
        "assumptions": [
            f"Search plan (attempt {retry_count + 1}): titles={plan.title_variants}, "
            f"where='{plan.location}', country='{plan.country_code}', max_days_old={plan.max_days_old}"
        ],
    }


# --- Node 4: Fetch Postings via LLM Tool Calling + Deduplication ---

def _deduplicate_postings(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    merged: list[dict[str, Any]] = []

    for job in existing + incoming:
        jid = str(job.get("job_id", "")).strip()
        sig = (
            job.get("title", "").strip().lower(),
            job.get("company", "").strip().lower(),
            job.get("location", "").strip().lower(),
        )
        if (jid and jid in seen_ids) or sig in seen_keys:
            continue
        if jid:
            seen_ids.add(jid)
        seen_keys.add(sig)
        merged.append(job)
    return merged


def fetch_postings_node(state: AgentState) -> dict[str, Any]:
    plan = state.get("search_plan", {})
    retry_count = state.get("retry_count", 0)
    existing_postings = list(state.get("postings", []))

    llm_with_tools = get_llm().bind_tools([search_adzuna_jobs], tool_choice="any")

    prompt = [
        SystemMessage(
            content=(
                "You have access to the `search_adzuna_jobs` tool. "
                "Execute the search plan by calling `search_adzuna_jobs` 1 to 2 times "
                "(e.g., once for the primary title variant and optionally once for the second variant). "
                "Always set results_per_page=50 and page=1 to maximize coverage per API call."
            )
        ),
        HumanMessage(content=f"Execute this search plan:\n{plan}"),
    ]

    ai_msg = llm_with_tools.invoke(prompt)
    tool_calls = getattr(ai_msg, "tool_calls", []) or []

    new_postings: list[dict[str, Any]] = []
    max_total_available = state.get("total_available", 0)
    errors: list[str] = []

    for call in tool_calls[:2]:
        args = call.get("args", {})
        res = search_adzuna_jobs.invoke(args)
        if res.get("status") == "ok":
            new_postings.extend(res.get("postings", []))
            max_total_available = max(max_total_available, int(res.get("total_available", 0)))
        else:
            errors.append(f"Tool error for {args}: {res.get('error', 'unknown error')}")

    deduped = _deduplicate_postings(existing_postings, new_postings)
    needs_more = len(deduped) < MIN_POSTINGS_THRESHOLD
    next_retry_count = retry_count + 1 if needs_more else retry_count

    notes = [
        f"Fetched {len(new_postings)} raw postings across {min(len(tool_calls), 2)} tool call(s); "
        f"{len(deduped)} unique postings total."
    ]
    if needs_more and next_retry_count > MAX_RETRIES:
        notes.append(
            f"Reached max broadening retries ({MAX_RETRIES}) with {len(deduped)} unique postings; "
            "continuing with available evidence."
        )

    return {
        "postings": deduped,
        "total_available": max_total_available,
        "retry_count": next_retry_count,
        "assumptions": notes,
        "errors": errors,
    }


# --- Node 5: Analyze the Market (Deterministic Stats + Batched Skill Extraction) ---

def analyze_market_node(state: AgentState) -> dict[str, Any]:
    postings = state.get("postings", [])
    total_available = state.get("total_available", len(postings))

    demand_stats = compute_demand_stats(postings, total_available)
    comp_stats = compute_compensation_stats(postings)
    skill_counts, num_batches = extract_skills_in_batches(
        postings, llm=get_llm(), batch_size=40
    )

    notes = [
        f"Analyzed {len(postings)} postings across {num_batches} skill-extraction batch(es).",
        comp_stats["note"],
    ]
    return {
        "comp_stats": {**comp_stats, "demand": demand_stats},
        "skill_counts": skill_counts,
        "top_employers": demand_stats["top_employers"],
        "assumptions": notes,
    }


# --- Node 6: Generate Structured Market Brief (Pydantic -> JSON + Markdown) ---

def generate_brief_node(state: AgentState) -> dict[str, Any]:
    postings = state.get("postings", [])
    comp_and_demand = state.get("comp_stats", {})
    skill_counts = state.get("skill_counts", [])
    top_employers = state.get("top_employers", [])

    llm = get_llm().with_structured_output(MarketBrief, method="json_schema")

    prompt = [
        SystemMessage(
            content=(
                "You are a senior Talent Market Analyst at Joveo writing an evidence-backed Market Brief.\n"
                "Rules:\n"
                "- Ground EVERY number strictly in the provided analytics JSON. Never invent salaries or counts.\n"
                "- Assign confidence tags using these explicit thresholds:\n"
                "  * High: evidence_count >= 25 and consistent signal\n"
                "  * Medium: evidence_count between 10 and 24, or partial/mixed signal\n"
                "  * Low: evidence_count < 10 (directional only)\n"
                "- Include 4 to 6 concrete insights covering demand/volume, top employers, compensation (or disclosure gap), and top skills.\n"
                "- If disclosed_count == 0, state clearly in salary_band that explicit pay was not disclosed and give a Low-confidence caveat.\n"
                "- Pick exactly one hiring_outlook: 'Favourable', 'Competitive', or 'Hard to fill' with a sharp one-line reason.\n"
                "- Populate run_notes accurately with the questions_asked, answers_given, postings_analyzed, and key assumptions."
            )
        ),
        HumanMessage(
            content=(
                f"Role: {state.get('role')}\n"
                f"Location: {state.get('location')}\n"
                f"Postings analyzed: {len(postings)}\n"
                f"Demand & Compensation stats: {comp_and_demand}\n"
                f"Top employers: {top_employers}\n"
                f"Top skills (counted once per posting): {skill_counts}\n"
                f"Clarifying questions asked: {state.get('clarifying_questions', [])}\n"
                f"Clarifying answers given: {state.get('clarification_answers', [])}\n"
                f"Run trace / assumptions: {state.get('assumptions', [])}\n"
                f"Errors encountered: {state.get('errors', [])}"
            )
        ),
    ]

    brief: MarketBrief = llm.invoke(prompt)
    brief_dict = brief.model_dump()
    brief_dict["run_notes"]["questions_asked"] = state.get("clarifying_questions", [])
    brief_dict["run_notes"]["answers_given"] = state.get("clarification_answers", [])
    brief_dict["run_notes"]["postings_analyzed"] = len(postings)

    markdown_text = render_brief_markdown(brief_dict)
    return {
        "market_brief": brief_dict,
        "markdown_brief": markdown_text,
    }


# --- Routing Functions ---

def route_after_intake(state: AgentState) -> Literal["clarify", "plan_search"]:
    return "clarify" if state.get("needs_clarification") else "plan_search"


def route_after_fetch(state: AgentState) -> Literal["plan_search", "analyze_market"]:
    postings_count = len(state.get("postings", []))
    retry_count = state.get("retry_count", 0)
    if postings_count < MIN_POSTINGS_THRESHOLD and retry_count <= MAX_RETRIES:
        return "plan_search"
    return "analyze_market"