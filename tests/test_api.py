import httpx

from deep_research_agent import api
from deep_research_agent.evidence import build_claim_evidence
from deep_research_agent.models import (
    CitationAssessment,
    CitationIssue,
    GapAnalysis,
    ResearchJob,
    ResearchPlan,
    ResearchReport,
    SourceRecord,
)


class FailingService:
    async def run(self, request):
        raise RuntimeError("provider-secret-details")


class StubJobManager:
    def __init__(self):
        self.job = None

    async def submit(self, request):
        self.job = ResearchJob(run_id="job123", request=request, status="queued")
        return self.job

    async def get(self, run_id):
        return self.job

    async def events(self, run_id):
        yield self.job


class StubReportService:
    def __init__(self, report):
        self.report = report

    async def load(self, run_id):
        return self.report if run_id == self.report.run_id else None


async def test_research_endpoint_does_not_expose_internal_exception(monkeypatch):
    monkeypatch.setattr(api, "_service", FailingService())
    transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/research",
            json={"question": "Explain safe API error handling for research agents"},
        )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Research run failed. Check the server logs and run trace."
    }
    assert "provider-secret-details" not in response.text


async def test_background_job_endpoints_return_status_and_sse(monkeypatch):
    manager = StubJobManager()
    monkeypatch.setattr(api, "_job_manager", manager)
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        created = await client.post(
            "/jobs",
            json={"question": "Explain background execution for research agents"},
        )
        status_response = await client.get("/jobs/job123")
        events = await client.get("/jobs/job123/events")

    assert created.status_code == 202
    assert created.json()["run_id"] == "job123"
    assert status_response.json()["status"] == "queued"
    assert events.headers["content-type"].startswith("text/event-stream")
    assert "event: progress" in events.text
    assert '"run_id": "job123"' in events.text


async def test_claim_evidence_api_and_inspection_page(monkeypatch):
    source = SourceRecord(
        id="S1",
        title="Checkpoint guide",
        url="https://example.com/checkpoints",
        content="Durable checkpoints preserve completed workflow state.",
    )
    answer = "Durable checkpoints preserve completed workflow state [S1]."
    warning = CitationIssue(
        claim="Official documentation is missing",
        reason="<No acceptable references>",
        severity="high",
    )
    assessment = CitationAssessment(valid=False, issues=[warning])
    claims, summary = build_claim_evidence(answer, [source], assessment)
    report = ResearchReport(
        run_id="evidence123",
        question="Explain durable workflow checkpoints",
        answer_markdown=answer,
        plan=ResearchPlan(objective="Explain checkpoints", subquestions=["How?"]),
        sources=[source],
        iterations=1,
        gap_analysis=GapAnalysis(enough_evidence=True, coverage_score=1),
        citation_assessment=assessment,
        claim_evidence=claims,
        claim_evidence_summary=summary,
    )
    monkeypatch.setattr(api, "_service", StubReportService(report))
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        evidence_response = await client.get("/runs/evidence123/evidence")
        inspection_response = await client.get("/runs/evidence123/inspect")

    assert evidence_response.status_code == 200
    assert evidence_response.json()["claims"][0]["status"] == "linked"
    assert evidence_response.json()["method"] == "deterministic-lexical-v3"
    assert evidence_response.json()["unassigned_verifier_issues"] == [warning.model_dump()]
    assert inspection_response.status_code == 200
    assert inspection_response.headers["content-type"].startswith("text/html")
    assert inspection_response.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" in inspection_response.headers["content-security-policy"]
    assert "声明级证据检查" in inspection_response.text
    assert "&lt;No acceptable references&gt;" in inspection_response.text
