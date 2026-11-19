# Deep Research Agent

An evidence-first research agent that plans a question, searches the public web,
extracts evidence, identifies coverage gaps, writes a cited report, and verifies
its citations. The repository starts with a deliberately small orchestration core
that can be evaluated and extended without rewriting the application.

## Try the offline demo

Run from a repository checkout with Python 3.11+ and `uv`:

```powershell
uv sync --extra dev --frozen
uv run --frozen python -m examples.offline_demo
```

The demo calls the real job API in-process with local fixtures and temporary SQLite storage. It
submits a job, observes planning progress, cancels during retrieval, reads the SSE state, and
resumes the same job without rerunning planning. Open the printed `offline-inspector.html` path
to inspect a claim linked to its source excerpt. It works without model or search API keys.

See [review set v1 results](docs/benchmark-v1.md) for the 30-run comparison, rubric scores, a
failure case, and the reproduction command.

## Current MVP

- Structured research plans and bounded multi-round research
- Parallel search and page retrieval
- Source deduplication and normalized evidence records
- Public-network-only page fetcher with redirect validation
- Gap analysis and follow-up query generation
- Inline source IDs and independent citation verification
- Search-query, source-count, model-call, and soft elapsed-time budgets
- Retry with exponential backoff for transient search and page-fetch failures
- Token/search accounting and optional model-cost estimation
- Sanitized step-level execution trace persisted with every JSON report
- Graceful model-failure artifacts and safe public API errors
- JSON run persistence and retrieval API
- Deterministic orchestration tests that do not call paid APIs
- Reproducible evaluation runner with JSON and standalone HTML reports
- Case and aggregate answer, citation, retrieval, reliability, latency, token, and cost metrics
- Development evaluation suite spanning comparison, freshness, multi-hop, safety, and reliability
- Stage-specific output-token limits and globally bounded evidence context
- Full, verifier-free, and one-shot profiles with controlled ablation reports
- Durable SQLite graph checkpoints and resumable background jobs
- Polling and server-sent-event progress, cancellation, and restart recovery
- Deterministic claim-level evidence records with source excerpts and verifier flags
- Safe standalone citation-inspection page for every completed run

## Architecture

```text
Question -> Plan -> Search/fetch -> Gap analysis -- insufficient --> Search/fetch
                                      |
                                   sufficient
                                      v
                              Report -> Verify -- invalid --> Search/fetch
                                          |
                                        valid
                                          v
                                      Persist
```

See [docs/architecture.md](docs/architecture.md) for design boundaries and extension points.

## Quick start

Requirements: Python 3.11+ and [uv](https://docs.astral.net/uv/).

```powershell
uv sync --extra dev
Copy-Item .env.example .env
```

Add your own OpenAI-compatible model key and Tavily search key to `.env`:

```dotenv
DRA_OPENAI_API_KEY=your-key
DRA_OPENAI_MODEL=deepseek-flash
DRA_OPENAI_BASE_URL=https://api.deepseek.com
DRA_TAVILY_API_KEY=your-key
```

Run the API:

```powershell
uv run uvicorn deep_research_agent.api:app --reload
```

Open `http://127.0.0.1:8000/docs`, or start one run from the terminal:

```powershell
uv run deep-research "Compare LangGraph and Pydantic AI for a production research agent"
```

Override execution budgets when needed:

```powershell
uv run deep-research "Your research question" `
  --max-iterations 3 `
  --max-search-queries 12 `
  --max-total-sources 20 `
  --max-model-calls 10 `
  --max-elapsed-seconds 300
```

Every response includes `metrics` and `trace`. Model pricing defaults to zero because
OpenAI-compatible providers use different rates. Set
`DRA_INPUT_COST_PER_MILLION_TOKENS_USD` and
`DRA_OUTPUT_COST_PER_MILLION_TOKENS_USD` if you want a cost estimate. Tavily accounting
uses `DRA_SEARCH_CREDITS_PER_QUERY` (default: `2`) as an explicit configurable estimate.
Stage-specific output and context defaults are listed in
[docs/optimization.md](docs/optimization.md).

The API exposes:

- `GET /health` — configuration and service health
- `POST /research` — run a bounded research task
- `GET /runs/{run_id}` — retrieve a persisted report
- `GET /runs/{run_id}/evidence` — retrieve the claim-to-source evidence map
- `GET /runs/{run_id}/inspect` — open the local citation-inspection page
- `POST /jobs` — submit a background task and immediately receive its job record
- `GET /jobs/{run_id}` — inspect durable status and completed graph steps
- `GET /jobs/{run_id}/events` — stream status changes as server-sent events
- `POST /jobs/{run_id}/cancel` — cancel after the current await point and preserve checkpoints
- `POST /jobs/{run_id}/resume` — resume a cancelled, failed, or interrupted job

See [docs/runtime.md](docs/runtime.md) for the phase-four lifecycle and PowerShell examples.
See [docs/evidence.md](docs/evidence.md) for phase-five evidence statuses and limitations.

## Test and quality checks

Tests use deterministic fake model and search implementations, so no API keys are required.

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Evaluation direction

Run one low-cost evaluation case first:

```powershell
.\.venv\Scripts\python.exe -m deep_research_agent.eval_cli `
  --limit 1 --max-search-queries 2 --max-model-calls 4
```

Run the development suite with the default evaluation budget:

```powershell
.\.venv\Scripts\python.exe -m deep_research_agent.eval_cli
```

Each experiment produces a machine-readable JSON artifact and a standalone HTML dashboard under
`data/evaluations/`. The manifest freezes the dataset hash, model, request budgets, runtime, and
Git state. See [docs/evaluation.md](docs/evaluation.md) for metric definitions and limitations.

Run a one-case controlled comparison:

```powershell
.\.venv\Scripts\python.exe -m deep_research_agent.eval_cli `
  --limit 1 --profiles full no_verification one_shot
```

`data/evals/questions.jsonl` is a small development suite, not an external benchmark. The next
evaluation milestone is to create separate development and held-out sets, then compare:

1. Independent blinded model judging
2. Human-review calibration
3. Held-out regression gates

Track answer correctness, citation correctness, citation completeness, source quality, latency,
tool failures, model usage, and cost per successful task. Never report benchmark numbers without
preserving the configuration and run traces that produced them.

## Security boundary

Web content is untrusted. It is wrapped as data in model prompts, private and local destinations
are blocked by the page fetcher, credential-bearing URLs are rejected, and research execution is
bounded by explicit iteration and result limits. This MVP does not execute code downloaded from
the web.

These controls reduce risk but are not a complete production security review. See
[docs/architecture.md](docs/architecture.md) for known limitations.

## Near-term roadmap

- Search-provider fallback and PDF extraction
- OpenTelemetry export for the existing local trace
- Independent blinded judge and human-review calibration for proxy metrics
- Human approval before expensive follow-up rounds
