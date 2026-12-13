# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture
The agent is built as an explicit 6-node LangGraph `StateGraph` (`intake` → `clarify` → `plan_search` → `fetch_postings` → `analyze_market` → `generate_brief`) backed by a typed `AgentState` schema (`src/state.py`) and Pydantic v2 models for all structured LLM outputs.

Two core design decisions drive reliability and traceability:
- **Graph-level routing:** Both decisions—whether to pause for user clarification (`route_after_intake`) and whether to broaden and retry fetching (`route_after_fetch`, capped at 2 retries)—are explicit conditional edges in the graph rather than hidden loops inside prompts.
- **Separation of math and language:** Demand volume, recency, top employers, and annualized compensation statistics (median, P25–P75, disclosure rate) are computed deterministically in Python (`src/analysis.py`). The LLM handles ambiguity detection, search planning, tool calling (`search_adzuna_jobs`), batched skill extraction (chunks of 40 postings to safely scale past 200+ postings), and structured brief synthesis. Every number in the brief traces directly back to real postings.

## 2. Human-in-the-Loop (HITL)
Ambiguity is evaluated in `intake_node` using structured output. If both role and location are specific (e.g., *"Data Analyst, Bangalore"*), the graph skips the pause and routes directly to `plan_search`. If either is generic or overly broad (e.g., *"Engineer, Texas"*), the graph routes to `clarify_node`, which pauses execution via LangGraph's `interrupt({"questions": ...})`.

Because LangGraph re-executes an interrupted node from its first line upon resume, `clarify_node` is intentionally kept minimal: generating the 1–3 targeted questions happens in `intake_node`, while `clarify_node` only pauses and records the returned answers. Both the CLI (`main.py`) and Streamlit UI (`app.py`) resume on the exact same `thread_id` via `Command(resume=answers)` using `MemorySaver`, and all clarifying Q&A pairs are preserved in the brief's `run_notes`.

## 3. Failure Modes
- **Truncated descriptions undercount skills:** Adzuna's search endpoint returns short description snippets rather than full job descriptions, so extracted skill counts represent conservative lower bounds.
- **Salary period heuristics:** When postings list hourly or monthly figures without explicit period metadata, `_annualize_if_needed()` applies currency-specific thresholds to annualize them; edge cases (such as part-time contracts or outlier stipends) can still skew small samples.
- **Sparse pay disclosure:** In markets with low salary transparency (e.g., 10.2% in our Bangalore Data Analyst run), the median and middle 50% reflect a small subset of postings. We mitigate this by excluding Adzuna-predicted salaries and tagging low-sample insights as `Low` confidence.
- **Vague clarifications:** If a user submits an empty or still-vague answer during `interrupt()`, the agent proceeds with best-effort assumptions instead of looping indefinitely and logs the assumption in `run_notes`.

## 4. What's Next
With more time, I would add:
1. **Parallel batch analysis** using LangGraph's `Send` API to reduce latency when analyzing >200 postings.
2. **A second HITL checkpoint** allowing the user to review or edit the `SearchPlan` before executing API calls.
3. **Persistent checkpointing and long-term memory** (`PostgresSaver` + LangGraph `Store`) to survive process restarts and remember user preferences (e.g., default currency or target markets) across runs.
4. **Multi-source job aggregation** combining Adzuna with a second jobs API to improve salary coverage and full-JD skill recall.