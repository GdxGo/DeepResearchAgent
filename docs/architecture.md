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

The model and tool protocols are intentionally narrow. Evaluation fakes implement the same
contracts, making graph behavior deterministic in unit tests.

## State transitions

The first plan creates a bounded list of search queries. A research round searches those queries
in parallel, fetches newly discovered pages with limited concurrency, and deduplicates sources by
normalized URL. Gap analysis either schedules focused follow-up queries or advances to synthesis.
Citation verification can schedule one final evidence-repair round while budget remains.

## Current persistence boundary

Version 0.1 persists the final `ResearchReport` atomically as JSON. The graph state itself is not
yet checkpointed. The next persistence milestone is to add a LangGraph checkpointer and a stable
thread ID so interrupted runs resume from their last completed node.

## Security limitations

The fetcher blocks URLs whose resolved address is not globally routable and revalidates redirect
targets. A production deployment should additionally use an egress proxy, DNS rebinding defenses,
response MIME sniffing, strict download limits, domain policies, and isolated document parsers.
Model prompts explicitly label page content as untrusted, but prompt-injection resistance must be
measured rather than assumed.

## Evaluation boundary

Unit tests verify orchestration and safety invariants. They do not measure research quality.
Quality evaluation belongs in a separate runner that freezes model, prompt, provider, dataset,
randomness, and budget configuration for every experiment.

