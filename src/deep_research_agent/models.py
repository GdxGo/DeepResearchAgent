"""Typed domain models shared by the API, graph, and evaluation code."""

from datetime import UTC, datetime

from pydantic import BaseModel, Field, HttpUrl


class ResearchRequest(BaseModel):
    """User-controlled inputs with explicit execution limits."""

    question: str = Field(min_length=8, max_length=2_000)
    max_iterations: int = Field(default=3, ge=1, le=5)
    max_results_per_query: int = Field(default=4, ge=1, le=8)


class ResearchPlan(BaseModel):
    """Structured plan produced before tools are called."""

    objective: str
    subquestions: list[str] = Field(min_length=1, max_length=8)
    source_preferences: list[str] = Field(default_factory=list)
    completion_criteria: list[str] = Field(default_factory=list)


class SourceRecord(BaseModel):
    """Normalized source returned by any search provider."""

    id: str = ""
    title: str
    url: HttpUrl
    snippet: str = ""
    content: str = ""
    published_at: str | None = None
    relevance_score: float | None = Field(default=None, ge=0, le=1)
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class GapAnalysis(BaseModel):
    """Coverage decision after a research round."""

    enough_evidence: bool
    coverage_score: float = Field(ge=0, le=1)
    missing_topics: list[str] = Field(default_factory=list)
    follow_up_queries: list[str] = Field(default_factory=list, max_length=6)
    reasoning: str = ""


class CitationIssue(BaseModel):
    """A report statement that is unsupported or incorrectly cited."""

    claim: str
    citation_id: str | None = None
    reason: str
    severity: str = Field(pattern="^(low|medium|high)$")


class CitationAssessment(BaseModel):
    """Semantic and structural citation-verification result."""

    valid: bool
    issues: list[CitationIssue] = Field(default_factory=list)


class ResearchReport(BaseModel):
    """Stable API response and persisted run artifact."""

    run_id: str
    question: str
    answer_markdown: str
    plan: ResearchPlan
    sources: list[SourceRecord]
    iterations: int
    gap_analysis: GapAnalysis
    citation_assessment: CitationAssessment
    errors: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
