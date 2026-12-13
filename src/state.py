from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional, TypedDict
from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    job_id: str
    title: str
    company: str = "Unknown"
    location: str = "Unknown"
    created_at: Optional[str] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False
    currency: str = "USD"
    description: str = ""
    url: str = ""


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job title search variants")
    location: str = Field(description="Normalized city, region, or country string")
    country_code: str = Field(
        default="us",
        description="2-letter lowercase Adzuna country code (e.g., 'in', 'us', 'gb')",
    )
    max_days_old: int = Field(default=30, description="Lookback window in days")
    target_postings: int = Field(default=50, description="Target number of postings")
    rationale: str = Field(default="", description="Why this plan was chosen or broadened")


class Insight(BaseModel):
    finding: str = Field(description="Specific evidence-backed market finding")
    confidence: Literal["High", "Medium", "Low"]
    evidence_count: int = Field(ge=0, description="Exact number of postings backing this finding")


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band: str = Field(description="Recommended range with currency and period, or caveat if unavailable")
    top_skills: list[str] = Field(description="Top skills to highlight in the job description")


class HiringOutlook(BaseModel):
    status: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="One-line justification grounded in data")


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_analyzed: int = 0
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str = Field(description="2-3 sentence executive summary of the market")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


class AgentState(TypedDict, total=False):
    raw_request: str
    role: str
    location: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]

    needs_clarification: bool
    clarifying_questions: list[str]
    clarification_answers: list[str]

    search_plan: dict[str, Any]
    retry_count: int
    postings: list[dict[str, Any]]
    total_available: int

    comp_stats: dict[str, Any]
    skill_counts: list[dict[str, Any]]
    top_employers: list[dict[str, Any]]

    market_brief: dict[str, Any]
    markdown_brief: str

    assumptions: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]