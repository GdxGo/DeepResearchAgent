"""Durable background-job orchestration for research runs."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from deep_research_agent.models import ResearchJob, ResearchRequest
from deep_research_agent.service import ResearchService

_TERMINAL_STATUSES = {"cancelled", "failed", "completed"}
_RESUMABLE_STATUSES = {"cancelled", "failed", "interrupted"}
_STALE_STATUSES = {"queued", "running", "cancelling"}


class JobNotFoundError(LookupError):
    """Raised when a requested job ID has no durable record."""


class InvalidJobTransitionError(RuntimeError):
    """Raised when cancel or resume is not valid for a job's current status."""


class ResearchJobManager:
    """Schedule runs, persist lifecycle metadata, and expose progress events."""

    def __init__(self, service: ResearchService, *, job_directory: Path) -> None:
        if not service.supports_resume:
            raise ValueError("Background jobs require a checkpoint-enabled research service.")
        self._service = service
        self._job_directory = job_directory
        self._jobs: dict[str, ResearchJob] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._subscribers: dict[str, set[asyncio.Queue[ResearchJob]]] = {}
        self._logger = logging.getLogger(__name__)
        self._load_jobs()

    async def submit(self, request: ResearchRequest) -> ResearchJob:
        run_id = uuid4().hex
        job = ResearchJob(run_id=run_id, request=request)
        self._jobs[run_id] = job
        await self._save(job)
        self._schedule(job, resume=False)
        return job.model_copy(deep=True)

    async def get(self, run_id: str) -> ResearchJob:
        job = self._jobs.get(run_id)
        if job is None:
            raise JobNotFoundError(run_id)
        return job.model_copy(deep=True)

    async def cancel(self, run_id: str) -> ResearchJob:
        job = self._require(run_id)
        if job.status not in {"queued", "running"}:
            raise InvalidJobTransitionError(f"Job {run_id} cannot be cancelled while {job.status}.")
        job.status = "cancelling"
        job.updated_at = datetime.now(UTC)
        await self._save(job)
        task = self._tasks.get(run_id)
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if job.status == "cancelling":
            job.status = "cancelled"
            job.resumable = True
            job.finished_at = datetime.now(UTC)
            job.updated_at = job.finished_at
            await self._save(job)
        return await self.get(run_id)

    async def resume(self, run_id: str) -> ResearchJob:
        job = self._require(run_id)
        if job.status not in _RESUMABLE_STATUSES:
            raise InvalidJobTransitionError(f"Job {run_id} cannot be resumed while {job.status}.")
        job.status = "queued"
        job.current_step = None
        job.error = None
        job.resumable = False
        job.finished_at = None
        job.updated_at = datetime.now(UTC)
        await self._save(job)
        self._schedule(job, resume=True)
        return job.model_copy(deep=True)

    async def wait(self, run_id: str) -> ResearchJob:
        self._require(run_id)
        task = self._tasks.get(run_id)
        if task is not None:
            try:
                await task
            except asyncio.CancelledError:
                pass
        return await self.get(run_id)

    async def events(self, run_id: str) -> AsyncIterator[ResearchJob]:
        """Yield the current record and every later update until a terminal state."""

        queue: asyncio.Queue[ResearchJob] = asyncio.Queue(maxsize=16)
        subscribers = self._subscribers.setdefault(run_id, set())
        subscribers.add(queue)
        try:
            current = await self.get(run_id)
            yield current
            if current.status in _TERMINAL_STATUSES:
                return
            while True:
                job = await queue.get()
                yield job
                if job.status in _TERMINAL_STATUSES:
                    return
        finally:
            subscribers.discard(queue)
            if not subscribers:
                self._subscribers.pop(run_id, None)

    async def close(self) -> None:
        tasks = [task for task in self._tasks.values() if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._service.close()

    def _schedule(self, job: ResearchJob, *, resume: bool) -> None:
        task = asyncio.create_task(
            self._execute(job.run_id, resume=resume),
            name=f"research-job-{job.run_id}",
        )
        self._tasks[job.run_id] = task

    async def _execute(self, run_id: str, *, resume: bool) -> None:
        job = self._require(run_id)
        now = datetime.now(UTC)
        job.status = "running"
        job.started_at = job.started_at or now
        job.updated_at = now
        await self._save(job)

        async def progress(node_name: str) -> None:
            job.current_step = node_name
            if node_name not in job.completed_steps:
                job.completed_steps.append(node_name)
            job.updated_at = datetime.now(UTC)
            await self._save(job)

        try:
            await self._service.run(
                job.request,
                run_id=run_id,
                resume=resume,
                progress_callback=progress,
            )
        except asyncio.CancelledError:
            job.status = "cancelled"
            job.resumable = True
            job.error = None
            job.finished_at = datetime.now(UTC)
            job.updated_at = job.finished_at
            await self._save(job)
            raise
        except Exception:
            self._logger.exception("Background research job %s failed", run_id)
            job.status = "failed"
            job.resumable = True
            job.error = "Research run failed; inspect the server logs for details."
            job.finished_at = datetime.now(UTC)
            job.updated_at = job.finished_at
            await self._save(job)
        else:
            job.status = "completed"
            job.report_available = True
            job.resumable = False
            job.error = None
            job.finished_at = datetime.now(UTC)
            job.updated_at = job.finished_at
            await self._save(job)
        finally:
            self._tasks.pop(run_id, None)

    def _load_jobs(self) -> None:
        self._job_directory.mkdir(parents=True, exist_ok=True)
        for path in self._job_directory.glob("*.json"):
            try:
                job = ResearchJob.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                self._logger.exception("Ignoring invalid job record %s", path)
                continue
            if job.status in _STALE_STATUSES:
                job.status = "interrupted"
                job.resumable = True
                job.error = "The previous process stopped before this job completed."
                job.updated_at = datetime.now(UTC)
                self._persist(job)
            self._jobs[job.run_id] = job

    def _require(self, run_id: str) -> ResearchJob:
        job = self._jobs.get(run_id)
        if job is None:
            raise JobNotFoundError(run_id)
        return job

    async def _save(self, job: ResearchJob) -> None:
        await asyncio.to_thread(self._persist, job)
        snapshot = job.model_copy(deep=True)
        for queue in self._subscribers.get(job.run_id, set()):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(snapshot)

    def _persist(self, job: ResearchJob) -> None:
        self._job_directory.mkdir(parents=True, exist_ok=True)
        path = self._job_directory / f"{job.run_id}.json"
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(job.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(path)
