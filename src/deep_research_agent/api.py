"""FastAPI entrypoint for local development."""

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse, StreamingResponse

from deep_research_agent.config import Settings
from deep_research_agent.evidence import unassigned_verifier_issues
from deep_research_agent.inspection import render_evidence_inspector
from deep_research_agent.jobs import (
    InvalidJobTransitionError,
    JobNotFoundError,
    ResearchJobManager,
)
from deep_research_agent.models import (
    CLAIM_EVIDENCE_METHOD,
    ClaimEvidenceBundle,
    ResearchJob,
    ResearchReport,
    ResearchRequest,
)
from deep_research_agent.service import ConfigurationError, ResearchService, create_service
from deep_research_agent.studio import project, render


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    global _job_manager, _service
    if _job_manager is not None:
        await _job_manager.close()
    elif _service is not None:
        await _service.close()
    _job_manager = None
    _service = None


app = FastAPI(
    title="Deep Research Agent",
    version="0.1.0",
    description="Evidence-first research with explicit limits and citation verification.",
    lifespan=_lifespan,
)

_settings = Settings()
_service: ResearchService | None = None
_job_manager: ResearchJobManager | None = None
_logger = logging.getLogger(__name__)


def _get_service() -> ResearchService:
    global _service
    if _service is None:
        try:
            _service = create_service(_settings, enable_checkpoints=True)
        except ConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _service


def _get_job_manager() -> ResearchJobManager:
    global _job_manager
    if _job_manager is None:
        _job_manager = ResearchJobManager(
            _get_service(),
            job_directory=_settings.job_directory,
        )
    return _job_manager


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "research_configured": _settings.is_configured,
        "model": _settings.openai_model,
        "knowledge_backend": _settings.kb_backend,
        "background_jobs": "sqlite-checkpointed",
        "claim_evidence": CLAIM_EVIDENCE_METHOD,
    }


@app.post("/research", response_model=ResearchReport)
async def research(request: ResearchRequest) -> ResearchReport:
    try:
        return await _get_service().run(request)
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        _logger.exception("Research run failed")
        raise HTTPException(
            status_code=500,
            detail="Research run failed. Check the server logs and run trace.",
        ) from exc


@app.get("/runs/{run_id}", response_model=ResearchReport)
async def get_run(run_id: str) -> ResearchReport:
    report = await _get_service().load(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return report


@app.get("/runs/{run_id}/evidence", response_model=ClaimEvidenceBundle)
async def get_run_evidence(run_id: str) -> ClaimEvidenceBundle:
    report = await get_run(run_id)
    return ClaimEvidenceBundle(
        run_id=report.run_id,
        question=report.question,
        summary=report.claim_evidence_summary,
        claims=report.claim_evidence,
        unassigned_verifier_issues=unassigned_verifier_issues(report),
        method=report.claim_evidence_method or CLAIM_EVIDENCE_METHOD,
    )


@app.get("/runs/{run_id}/replay", response_class=HTMLResponse)
async def replay_run(run_id: str) -> HTMLResponse:
    report = await get_run(run_id)
    return HTMLResponse(
        render([project(report)]),
        headers={
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "DENY",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/runs/{run_id}/inspect", response_class=HTMLResponse)
async def inspect_run(run_id: str) -> HTMLResponse:
    report = await get_run(run_id)
    return HTMLResponse(
        render_evidence_inspector(report),
        headers={
            "Content-Security-Policy": (
                "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
            ),
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.post("/jobs", response_model=ResearchJob, status_code=status.HTTP_202_ACCEPTED)
async def create_job(request: ResearchRequest) -> ResearchJob:
    return await _get_job_manager().submit(request)


@app.get("/jobs/{run_id}", response_model=ResearchJob)
async def get_job(run_id: str) -> ResearchJob:
    try:
        return await _get_job_manager().get(run_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc


@app.post("/jobs/{run_id}/cancel", response_model=ResearchJob)
async def cancel_job(run_id: str) -> ResearchJob:
    try:
        return await _get_job_manager().cancel(run_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    except InvalidJobTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/jobs/{run_id}/resume", response_model=ResearchJob, status_code=202)
async def resume_job(run_id: str) -> ResearchJob:
    try:
        return await _get_job_manager().resume(run_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    except InvalidJobTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/jobs/{run_id}/events")
async def job_events(run_id: str) -> StreamingResponse:
    manager = _get_job_manager()
    try:
        await manager.get(run_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc

    async def stream() -> AsyncIterator[str]:
        async for job in manager.events(run_id):
            payload = json.dumps(job.model_dump(mode="json"), ensure_ascii=False)
            yield f"event: progress\ndata: {payload}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
