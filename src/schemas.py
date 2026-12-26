from typing import List, Optional
from pydantic import BaseModel, Field


class Leader(BaseModel):
    name: str = Field(..., description="Full name of the executive, founder, or leader.")
    role: str = Field(..., description="Job title or role (e.g., CEO, Co-Founder, CTO).")
    linkedin_url: Optional[str] = Field(
        None, description="Direct LinkedIn profile URL (linkedin.com/in/...) if found."
    )


class ExtractedCompanyData(BaseModel):
    company_overview: str = Field(
        ...,
        description="A concise, strictly 2-sentence summary of what the company does.",
    )
    target_audience: str = Field(
        ...,
        description="Ideal Customer Profile (ICP) or target audience (e.g., 'Backend developers building scalable web apps').",
    )
    contact_points: List[str] = Field(
        default_factory=list,
        description="Public or generic emails found on the site (e.g., contact@, sales@, support@).",
    )
    key_leadership: List[Leader] = Field(
        default_factory=list,
        description="Founders, executives, or leadership team members discovered.",
    )
    data_confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Estimated confidence score between 0.0 and 1.0 based on completeness and clarity of source data.",
    )


class UsageMetrics(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class LeadEnrichmentResult(BaseModel):
    domain: str
    status: str  # "success" | "partial" | "failed"
    pages_crawled: List[str] = Field(default_factory=list)
    data: Optional[ExtractedCompanyData] = None
    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    error: Optional[str] = None