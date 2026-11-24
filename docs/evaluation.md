# Evaluation system

## Scope

The phase-two evaluator turns research runs into reproducible experiment artifacts. It does not
claim to provide a complete semantic correctness benchmark. Metrics that use string matching or
sentence heuristics are explicitly named as proxies.

## Case-level metrics

| Dimension | Metric | Interpretation |
| --- | --- | --- |
| Answer | `lexical_topic_coverage` | Fraction of required topic strings present in the answer; a deterministic recall proxy |
| Citation | `citation_id_precision` | Fraction of cited IDs that refer to collected sources |
| Citation | `citation_coverage_proxy` | Fraction of substantive answer units containing an inline source ID |
| Citation | `citation_verifier_passed` | Result of the agent's semantic citation-verification step |
| Retrieval | `source_content_rate` | Fraction of sources whose page content was fetched successfully |
| Retrieval | `source_domain_diversity` | Unique source domains divided by source count |
| Reliability | `hard_budget_adherence` | Model, search, source, and iteration limits were respected |
| Reliability | `soft_time_budget_met` | End-to-end latency stayed within the requested soft limit |
| Efficiency | usage fields | Latency, calls, searches, credits, sources, tokens, and estimated model cost |

`quality_score` is a transparent weighted score:

```text
0.35 topic coverage
+ 0.20 citation ID precision
+ 0.20 citation coverage proxy
+ 0.15 citation verifier result
+ 0.10 source content rate
```

A case passes only when its answer is non-empty, citation verification passes, hard budgets are
respected, and the score reaches the configured threshold. Soft elapsed time is reported but does
not fail a case because synthesis and verification are deliberately allowed to finish after the
soft research deadline.

## Aggregate metrics

The experiment summary reports pass rate, mean quality and component metrics, verifier pass rate,
budget-adherence rates, median and P95 latency, mean tokens, total tool/model calls, search credits,
and estimated model cost when pricing is configured.

Phase three adds comparable efficiency fields: deterministic quality proxy, evidence-context
characters, and output-token-budget adherence. See `docs/optimization.md` for controlled profiles
and ablation reporting.

## Reproducibility

Every experiment records the dataset path and SHA-256, model and base URL, request budgets, pass
threshold, Python and platform versions, Git commit, and dirty-worktree flag. Each underlying run
retains its own execution trace. API keys are never written to evaluation artifacts.

Run the entire development suite:

```powershell
.\.venv\Scripts\python.exe -m deep_research_agent.eval_cli
```

Use a one-case smoke test before spending a full evaluation budget:

```powershell
.\.venv\Scripts\python.exe -m deep_research_agent.eval_cli `
  --limit 1 --max-search-queries 2 --max-model-calls 4
```

Reports are written to `data/evaluations/` as JSON and standalone HTML. The output directory is
ignored by Git; selected benchmark artifacts can be copied into a versioned results directory
when they are ready to publish.

## Review set v1

`data/evals/review-set-v1.jsonl` is a separate 10-case pilot covering Git, Python 3.13 and SQLite.
Each row includes three factual checks in `review.facts`, primary references in `review.sources`,
and a common mistake in `review.pitfall`. The runner uses the question and `required_topics` only.
The reference answers and source list are reserved for review and are never sent to the research
model. Use `data/evals/questions.jsonl` while tuning and reserve this set for comparison.

To review a run, open the report referenced by its `run_id` and score each of the three facts as
1 if stated correctly, 0 if missing or contradicted. Accept equivalent wording. An explicit
statement of uncertainty can be appropriate, but receives 0 for an unanswered fact. Separately,
resolve each fact's inline citation and label it `supported`, `unsupported`, or `no citation`.
Read the cited passage before marking support. `linked` and the built-in verifier are useful
review cues. The scores depend on the actual answer and source passage.

The pilot uses one round, up to two logical searches, two results per query, four retained sources,
four model calls, and a 60-second soft limit per task. It therefore measures the three profiles
within a one-round budget. It does not measure the benefit of multiple repair rounds. Report
matched cases, provider failures, evidence retrieval rates, proxy score, and token/latency metrics
alongside any manual scores.

The first completed pilot is documented in [review set v1 results](benchmark-v1.md).
