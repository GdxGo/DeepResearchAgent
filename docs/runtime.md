# Phase four: durable background execution

## Goals and acceptance criteria

Phase four turns the research graph into an inspectable long-running task instead of requiring one
HTTP request to remain open for the entire run.

| Capability | Acceptance criterion | Evidence |
| --- | --- | --- |
| Background execution | `POST /jobs` returns `202` with a stable `run_id` before the report finishes | API contract test |
| Observable progress | Every completed graph node updates the durable job record and the SSE feed | lifecycle and API tests |
| Cancellation | An active task reaches `cancelled` and keeps its latest completed checkpoint | cancellation test |
| True resume | Resume continues from the pending node and does not call the completed planning node again | call-count assertion |
| Restart recovery | A cancelled checkpoint can be loaded by a new service instance and completed | restart test |
| Backward compatibility | Existing synchronous runs, evaluation, quality, and safety tests still pass | complete test suite |

## Lifecycle

```text
queued -> running -> completed
             |  \
             |   -> failed -> queued (resume)
             v
        cancelling -> cancelled -> queued (resume)

queued/running/cancelling -- process restart --> interrupted -> queued (resume)
```

`data/jobs/<run_id>.json` contains the small lifecycle record. `data/checkpoints.sqlite` contains
the serialized graph state after each completed node. `data/runs/<run_id>.json` appears only after
successful completion and remains the stable report artifact used by the earlier phases.

Docker Compose bind-mounts `./data` at `/app/data`. The default paths for reports, task metadata,
and SQLite checkpoints now all persist on the host, including any SQLite WAL sidecar files. Keep
custom storage paths under `/app/data` or mount those paths explicitly. To test recreation on a
Docker host, submit a job, wait for a checkpoint, cancel it, recreate the API container with
`docker compose up -d --force-recreate api`, then resume using the same job ID.

## Try it locally

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn deep_research_agent.api:app --reload
```

Submit a deliberately small background run:

```powershell
$body = @{
  question = "比较 LangGraph 与 Pydantic AI 的状态管理和测试能力"
  max_iterations = 1
  max_search_queries = 2
  max_total_sources = 4
  max_model_calls = 4
  max_elapsed_seconds = 120
} | ConvertTo-Json

$job = Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/jobs `
  -ContentType "application/json" `
  -Body $body

$job
```

Read progress using the returned ID:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/jobs/$($job.run_id)"
```

Cancellation and resumption use the same durable ID:

```powershell
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/jobs/$($job.run_id)/cancel"
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/jobs/$($job.run_id)/resume"
```

The SSE endpoint is `GET /jobs/<run_id>/events`. Browsers, `curl -N`, or any EventSource client can
consume it; the polling endpoint is more convenient in plain PowerShell.

## Local-security boundary

Checkpoints contain source text and generated intermediate state. Keep `data/` private and do not
open checkpoint databases supplied by another person. The SQLite serializer has a pickle fallback
for Pydantic URL values, so direct write access to the database is equivalent to local application
write access. SQLite is appropriate for this single-machine portfolio project, not a hardened
multi-tenant service.
