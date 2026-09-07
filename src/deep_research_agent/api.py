"""FastAPI entrypoint for local development."""

from fastapi import FastAPI, HTTPException

from deep_research_agent.config import Settings
from deep_research_agent.models import ResearchReport, ResearchRequest
from deep_research_agent.service import ConfigurationError, ResearchService, create_service

app = FastAPI(
    title="Deep Research Agent",
    version="0.1.0",
    description="Evidence-first research with explicit limits and citation verification.",
)

_settings = Settings()
_service: ResearchService | None = None


def _get_service() -> ResearchService:
    global _service
    if _service is None:
        try:
            _service = create_service(_settings)
        except ConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _service


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "research_configured": _settings.is_configured,
        "model": _settings.openai_model,
    }


@app.post("/research", response_model=ResearchReport)
async def research(request: ResearchRequest) -> ResearchReport:
    try:
        return await _get_service().run(request)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Research run failed: {type(exc).__name__}: {exc}",
        ) from exc


@app.get("/runs/{run_id}", response_model=ResearchReport)
async def get_run(run_id: str) -> ResearchReport:
    report = await _get_service().load(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return report
