from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import statistics
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field


# --- Skill Normalization & Canonicalization ---

SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "microsoft sql server": "SQL Server",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "js": "JavaScript",
    "ts": "TypeScript",
    "py": "Python",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "k8s": "Kubernetes",
    "ml": "Machine Learning",
    "ai": "AI",
    "nlp": "NLP",
    "genai": "Generative AI",
    "gen ai": "Generative AI",
    "react.js": "React",
    "reactjs": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
}


def canonicalize_skill(raw: str) -> str:
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    return cleaned


# --- Deterministic Demand & Employer Stats ---

def compute_demand_stats(postings: list[dict[str, Any]], total_available: int) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    ages_days: list[int] = []
    employers = Counter()

    for job in postings:
        company = (job.get("company") or "Unknown").strip()
        if company and company.lower() != "unknown":
            employers[company] += 1

        created = job.get("created_at")
        if created:
            try:
                dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
                age = max(0, (now - dt).days)
                ages_days.append(age)
            except ValueError:
                pass

    last_7d = sum(1 for d in ages_days if d <= 7)
    last_30d = sum(1 for d in ages_days if d <= 30)
    median_age = round(statistics.median(ages_days), 1) if ages_days else None

    top_employers = [
        {"company": name, "count": count} for name, count in employers.most_common(8)
    ]

    return {
        "analyzed_count": len(postings),
        "total_available": total_available,
        "posted_last_7_days": last_7d,
        "posted_last_30_days": last_30d,
        "median_age_days": median_age,
        "top_employers": top_employers,
    }


# --- Deterministic Compensation Stats (Annualized, Single Currency) ---

def _annualize_if_needed(amount: float, currency: str) -> float:
    """
    Heuristic normalization for inconsistent salary periods:
    - Very small values (e.g., < 200 in USD/GBP/EUR/CAD/AUD) are treated as hourly (* 2080).
    - Monthly values (e.g., 1,000-15,000 in USD or < 150,000 in INR) are annualized (* 12).
    """
    if currency in ("USD", "GBP", "EUR", "CAD", "AUD", "SGD"):
        if amount < 250:
            return amount * 2080
        if amount < 15000:
            return amount * 12
    elif currency == "INR":
        if amount < 1500:
            return amount * 2080
        if amount < 150000:
            return amount * 12
    return amount


def compute_compensation_stats(postings: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(postings)
    if total == 0:
        return {
            "currency": "USD",
            "period": "annual",
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "predicted_excluded": 0,
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
            "note": "No postings available to compute compensation.",
        }

    currencies = Counter(job.get("currency", "USD") for job in postings)
    primary_currency = currencies.most_common(1)[0][0]

    midpoints: list[float] = []
    predicted_count = 0

    for job in postings:
        if job.get("currency", primary_currency) != primary_currency:
            continue
        s_min = job.get("salary_min")
        s_max = job.get("salary_max")
        if s_min is None and s_max is None:
            continue
        if job.get("salary_is_predicted"):
            predicted_count += 1
            continue

        vals = [float(v) for v in (s_min, s_max) if v is not None and float(v) > 0]
        if not vals:
            continue
        raw_mid = sum(vals) / len(vals)
        midpoints.append(_annualize_if_needed(raw_mid, primary_currency))

    disclosed_count = len(midpoints)
    disclosure_rate = round((disclosed_count / total) * 100, 1)

    if disclosed_count == 0:
        return {
            "currency": primary_currency,
            "period": "annual",
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "predicted_excluded": predicted_count,
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
            "note": (
                f"0 of {total} postings disclosed explicit salary "
                f"({predicted_count} Adzuna-predicted estimates excluded)."
            ),
        }

    midpoints.sort()
    median_val = round(statistics.median(midpoints))
    if len(midpoints) >= 4:
        qs = statistics.quantiles(midpoints, n=4)
        p25, p75 = round(qs[0]), round(qs[2])
    else:
        p25, p75 = round(midpoints[0]), round(midpoints[-1])

    return {
        "currency": primary_currency,
        "period": "annual",
        "disclosed_count": disclosed_count,
        "disclosure_rate_pct": disclosure_rate,
        "predicted_excluded": predicted_count,
        "median": median_val,
        "p25": p25,
        "p75": p75,
        "min": round(midpoints[0]),
        "max": round(midpoints[-1]),
        "note": (
            f"{disclosed_count} of {total} postings ({disclosure_rate}%) disclosed explicit salary "
            f"in {primary_currency} (annualized; {predicted_count} predicted salaries excluded)."
        ),
    }


# --- Batched LLM Skill Extraction (Handles >200 Postings Safely) ---

class PostingSkills(BaseModel):
    job_id: str
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct technical and domain skills mentioned in this posting (canonical names, e.g., 'PostgreSQL', 'Python', 'SQL').",
    )


class BatchSkillExtraction(BaseModel):
    items: list[PostingSkills]


def extract_skills_in_batches(
    postings: list[dict[str, Any]],
    llm: Any,
    batch_size: int = 40,
) -> tuple[list[dict[str, Any]], int]:
    """
    Splits postings into batches (handles >200 postings cleanly), extracts distinct skills
    per posting, canonicalizes spelling variants, and counts each skill at most once per posting.
    """
    if not postings:
        return [], 0

    structured_llm = llm.with_structured_output(BatchSkillExtraction, method="json_schema")
    skill_counter: Counter[str] = Counter()
    num_batches = 0

    for start in range(0, len(postings), batch_size):
        batch = postings[start : start + batch_size]
        num_batches += 1

        compact_lines = []
        for idx, job in enumerate(batch):
            jid = job.get("job_id") or f"idx_{start + idx}"
            title = job.get("title", "")
            desc = (job.get("description") or "")[:500].replace("\n", " ")
            compact_lines.append(f"[{jid}] {title}: {desc}")

        prompt = [
            SystemMessage(
                content=(
                    "Extract key technical, analytical, and tool skills for each job posting.\n"
                    "Rules:\n"
                    "- Use canonical names (e.g., 'PostgreSQL' not 'Postgres', 'Power BI' not 'PowerBI', 'Excel' not 'MS Excel').\n"
                    "- Return at most 8 distinct skills per posting.\n"
                    "- Only include skills explicitly present in the title or description."
                )
            ),
            HumanMessage(content="\n".join(compact_lines)),
        ]

        try:
            result: BatchSkillExtraction = structured_llm.invoke(prompt)
            for item in result.items:
                unique_per_posting = {
                    canonicalize_skill(s) for s in item.skills if canonicalize_skill(s)
                }
                for skill in unique_per_posting:
                    skill_counter[skill] += 1
        except Exception:
            # Graceful fallback: never crash the run if one batch fails
            continue

    ranked = [
        {"skill": skill, "count": count}
        for skill, count in skill_counter.most_common(15)
    ]
    return ranked, num_batches


# --- Markdown Renderer for MarketBrief ---

def render_brief_markdown(brief: dict[str, Any]) -> str:
    lines = [
        f"# Talent Market Brief: {brief['role']} — {brief['location']}",
        "",
        "## Summary",
        brief["summary"],
        "",
        "## Key Insights",
    ]
    for ins in brief.get("insights", []):
        lines.append(
            f"- **[{ins['confidence']} Confidence | {ins['evidence_count']} postings]** {ins['finding']}"
        )

    rec = brief.get("recommendations", {})
    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {rec.get('suggested_job_title', 'N/A')}",
            f"- **Recommended Salary Band:** {rec.get('salary_band', 'N/A')}",
            f"- **Top Skills to Lead With:** {', '.join(rec.get('top_skills', [])) or 'N/A'}",
        ]
    )

    outlook = brief.get("hiring_outlook", {})
    lines.extend(
        [
            "",
            "## Hiring Outlook",
            f"**{outlook.get('status', 'N/A')}** — {outlook.get('reason', '')}",
        ]
    )

    notes = brief.get("run_notes", {})
    lines.extend(
        [
            "",
            "## Run Notes",
            f"- **Postings Analyzed:** {notes.get('postings_analyzed', 0)}",
        ]
    )
    qs = notes.get("questions_asked", [])
    ans = notes.get("answers_given", [])
    if qs:
        lines.append("- **Clarifying Q&A:**")
        for q, a in zip(qs, ans + ["(no answer)"] * max(0, len(qs) - len(ans))):
            lines.append(f"  - Q: {q}")
            lines.append(f"  - A: {a}")
    else:
        lines.append("- **Clarifying Q&A:** None (request was clear)")

    if notes.get("assumptions"):
        lines.append("- **Assumptions & Trace:**")
        for a in notes["assumptions"]:
            lines.append(f"  - {a}")

    return "\n".join(lines) + "\n"