# Cost optimization and ablation profiles

## Phase-three goals

Phase three makes efficiency a controlled variable instead of an accidental outcome. It limits
model output and evidence context per stage, records adherence, and provides three graph profiles
that can be evaluated with the same dataset and execution budgets.

## Stage limits

| Stage | Output-token limit | Evidence-context limit |
| --- | ---: | ---: |
| Planning | 2,048 | No source evidence |
| Gap analysis | 2,048 | 8,000 characters |
| Report writing | 3,000 | 14,000 characters |
| Citation verification | 4,000 | 16,000 characters |

The context builder allocates the available character budget evenly across retained sources so a
single long page cannot crowd out every other source. The report prompt receives unresolved topic
names but not internal `coverage_score`, `enough_evidence`, or pending-query state. This prevents
orchestration metadata from being presented as source-backed facts.

Limits are configurable through `.env`; see `.env.example`. Every trace event records its evidence
characters and output-token limit. Aggregate runs report `evidence_context_characters`,
`output_token_limit_total`, and `output_token_budget_adherence`.

DeepSeek thinking is explicitly disabled by default with `DRA_REASONING_EFFORT=none`. Current
DeepSeek models otherwise enable high-effort thinking by default, and reasoning tokens can dominate
the billed output. Set the value to `low`, `high`, or `max` when a quality experiment intentionally
needs additional reasoning; the choice is stored in the experiment manifest.

## Controlled profiles

- `full`: plan, research, gap analysis, synthesis, and semantic citation verification.
- `no_verification`: the same research loop without the semantic citation-verification model call;
  structural citation-ID checks remain.
- `one_shot`: search the original question once, write an answer, and perform structural checks;
  planning, gap analysis, and semantic verification are disabled.

Run a one-case ablation matrix:

```powershell
.\.venv\Scripts\python.exe -m deep_research_agent.eval_cli `
  --limit 1 `
  --profiles full no_verification one_shot `
  --max-iterations 1 `
  --max-search-queries 2 `
  --max-model-calls 4
```

The evaluator writes one JSON/HTML pair per profile and an additional `ablation-*.json/html`
comparison. It rejects comparisons when dataset hashes or non-profile budgets differ.

The comparison uses `deterministic_quality_proxy` for all profiles because semantic verification
is deliberately absent from two variants. This proxy is useful for controlled regression checks,
but it is not a substitute for an independent blinded judge or human review.
