# Deep Research Agent

An evidence-first research agent that plans a question, searches the public web,
extracts evidence, identifies coverage gaps, writes a cited report, and verifies
its citations. The repository starts with a deliberately small orchestration core
that can be evaluated and extended without rewriting the application.

## Current MVP

- Structured research plans and bounded multi-round research
- Parallel search and page retrieval
- Source deduplication and normalized evidence records
- Public-network-only page fetcher with redirect validation
- Gap analysis and follow-up query generation
- Inline source IDs and independent citation verification
- JSON run persistence and retrieval API
- Deterministic orchestration tests that do not call paid APIs
- Starter evaluation dataset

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
DRA_OPENAI_MODEL=gpt-4.1-mini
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

The API exposes:

- `GET /health` — configuration and service health
- `POST /research` — run a bounded research task
- `GET /runs/{run_id}` — retrieve a persisted report

## Test and quality checks

Tests use deterministic fake model and search implementations, so no API keys are required.

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Evaluation direction

`data/evals/questions.jsonl` is a seed dataset, not a meaningful benchmark yet. Grow it into
separate development and held-out sets, then compare:

1. One-shot search-and-answer baseline
2. Plan-and-research loop
3. Research loop with citation verification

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

- Durable LangGraph checkpoints instead of final-result-only persistence
- Background runs with streaming progress and cancellation
- Claim-level evidence records and a citation inspection UI
- Search-provider fallback and PDF extraction
- OpenTelemetry traces with token and cost accounting
- Reproducible evaluation runner and HTML experiment report
- Human approval before expensive follow-up rounds

