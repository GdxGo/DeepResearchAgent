# Architecture notes

## Design goals

1. Every important factual claim should be traceable to collected evidence.
2. Research must stop predictably under explicit iteration and retrieval limits.
3. Model, search, and retrieval implementations must be replaceable.
4. Core orchestration must be testable without network calls or paid models.
5. Web content must be treated as untrusted input.

## Components

- `model_gateway.py` defines the model operations required by the graph and contains the first
  OpenAI-compatible adapter.
- `search.py` defines the provider-neutral search contract and a Tavily adapter.
- `fetcher.py` retrieves public HTML and rejects obvious SSRF destinations.
- `graph.py` owns the bounded plan/research/analyze/write/verify state machine.
- `service.py` assembles dependencies and persists stable report artifacts.
- `api.py` and `cli.py` are thin delivery layers.
- `jobs.py` owns durable background-job state transitions, progress fan-out, cancellation, and
  restart recovery.
- `evidence.py` deterministically splits reports into claims and links each citation to the most
  lexically relevant source excerpt.
- `inspection.py` renders the claim map as an escaped, dependency-free local inspection page.
- `evaluation.py` scores saved run artifacts, aggregates experiments, freezes configuration, and
  produces JSON and standalone HTML reports; `eval_cli.py` is its live-dataset entrypoint.

The model and tool protocols are intentionally narrow. Evaluation fakes implement the same
contracts, making graph behavior deterministic in unit tests.

## State transitions

The first plan creates a bounded list of search queries. A research round searches those queries
in parallel, fetches newly discovered pages with limited concurrency, and deduplicates sources by
normalized URL. Gap analysis either schedules focused follow-up queries or advances to synthesis.
In `full`, high-severity citation findings can trigger targeted retrieval while the round, search,
source, model, and soft time budgets allow it. The verifier can suggest a short search query about
the missing fact, official source, or required version. The graph bounds and deduplicates those
queries, then uses the new evidence and verification notes to rewrite and recheck the report.
This path skips another general gap analysis. If retrieval adds no usable source or rewriting
fails, the previous report and its assessment are kept. Decisions appear in the run trace under
`citation_repair` and `citation_repair_retrieval`.

## Execution budgets and trace

Each request limits iterations, search queries, total retained sources, model calls, and elapsed
time. The elapsed-time limit is soft: after it expires the graph stops scheduling additional
research but still attempts synthesis and verification so the run produces a useful artifact.
The model-call router reserves three calls for another general research round (analysis,
synthesis, verification), or two calls after verification for a targeted rewrite and recheck.
Phase-three profiles reuse the same graph while conditionally bypassing planning, gap analysis, or
semantic citation verification. This keeps baseline comparisons from drifting into separate code
paths. Evidence digests use a global per-stage character budget and fair per-source allocation.

Every model, search, page-fetch, and budget decision produces a sanitized `TraceEvent`. Reports
also include aggregate `RunMetrics`: elapsed time, model calls, search queries and estimated
credits, fetched pages, retained sources, provider-reported token usage, and optionally estimated
model cost. Prompts and full page contents are deliberately excluded from trace summaries.

Transient transport failures and HTTP 408/429/5xx responses are retried with bounded exponential
backoff. Exhausted or non-retryable failures become report errors instead of aborting the whole
run. Model failures likewise produce explicit fallback artifacts that remain inspectable.

## Claim-level evidence boundary

After the graph finishes, phase five derives `ClaimEvidenceRecord` objects without another model
call. Each record preserves the report sentence, citation IDs, best source excerpts, lexical
overlap, and any matching semantic-verifier issues. Reports produced before phase five are enriched
in memory when loaded, so existing artifacts remain inspectable.

The lexical status is deliberately separate from semantic verification. `linked` means that cited
source text shares enough meaningful terms with the claim; it does not prove the claim is true.
Medium- or high-severity verifier issues take priority and produce `flagged`. The inspection HTML
escapes report, issue, title, and excerpt text because all of them may originate from untrusted web
content.

## Persistence and execution boundary

Synchronous CLI and evaluation runs still persist only their final `ResearchReport`. API jobs use
the same `run_id` as a stable LangGraph thread ID and synchronously checkpoint every completed node
to SQLite before the next node starts. Job lifecycle metadata is atomically persisted as JSON.
After cancellation or a process restart, resumption loads the latest checkpoint and does not repeat
completed model or retrieval steps. Paused wall-clock time is excluded from the resumed active-time
budget.

SQLite is intentionally scoped to a single local application process. A multi-instance deployment
should replace it with a network database and distributed task queue without changing the graph or
job response models.

## Security limitations

The fetcher blocks URLs whose resolved address is not globally routable and revalidates redirect
targets. A production deployment should additionally use an egress proxy, DNS rebinding defenses,
response MIME sniffing, strict download limits, domain policies, and isolated document parsers.
Model prompts explicitly label page content as untrusted, but prompt-injection resistance must be
measured rather than assumed.

## Evaluation boundary

Unit tests verify orchestration and safety invariants. The phase-two evaluation runner adds
deterministic quality proxies and uses the graph's semantic citation-verification result. It
freezes model, provider endpoint, dataset hash, runtime, Git state, and budget configuration for
every experiment. The proxy metrics do not replace expert or held-out model judgments; their
limitations are documented in `docs/evaluation.md`.

## Optional versioned knowledge retrieval

A request for `hybrid`, `dense`, an explicit collection or knowledge-only mode enters
`bind_index` before planning. The graph saves the selected release in its first checkpoint.
A resumed search resolves this exact release. No task automatically publishes its own web
results. Import reviewed snapshots using the knowledge CLI to make them available to new tasks.

Within a research step, knowledge and web retrieval run concurrently unless web search is
disabled. Both use the configured query ceiling independently. The web counter alone drives
Tavily cost estimates. The two source lists share the source limit. Web pages are selected
using task BM25 in dense and hybrid modes. The knowledge reader performs exact cosine search
and optionally fuses it with corpus BM25 by reciprocal rank for each subquery. A worker
semaphore covers queue wait and execution, retaining a slot until its thread exits even
after caller cancellation. The query LRU holds 128 embeddings. The lexical cache holds two
releases per service. These limits do not bound the size of one release.

The checkpoint retains IDs and coordinates for ranked knowledge chunks. Each model stage
resolves these against the original snapshots, interleaves them with fresh web evidence and
applies its own context budget. The writing-stage spans are the authority for citation
inspection. The report identifies the requested strategy, pinned release and any fallbacks.
Keep the database volume, snapshot store and SQLite checkpoints together. Collections provide
namespacing only. Deploy this API within a trusted environment until you add access control.

See [week 2 measurements](knowledge-week2.md) for reproducibility, limits and failure modes.
