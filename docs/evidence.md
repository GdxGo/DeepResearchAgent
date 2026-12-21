# Phase five: claim-level evidence inspection

## Goals and acceptance criteria

Phase five makes the final report auditable below the document level. A reviewer can move from a
claim to its citation, source URL, best matching excerpt, lexical score, and semantic-verifier
warning without searching the raw JSON trace.

| Capability | Acceptance criterion | Evidence |
| --- | --- | --- |
| Claim extraction | Prose claims receive stable `C1`, `C2`, ... identifiers; headings, tables, and code fences are excluded | deterministic tests |
| Citation mapping | Every `[S<n>]` resolves to the matching collected source or is marked unknown | mapping tests |
| Evidence excerpts | Each known citation includes a bounded best-matching source excerpt and overlap score | excerpt tests |
| Risk fusion | Direct contradictions and medium/high semantic-verifier issues override lexical matching with `flagged` | verifier-priority test |
| Backward compatibility | Older report JSON is enriched when loaded and needs no new model call | service behavior |
| Inspection API | `GET /runs/{run_id}/evidence` returns the structured evidence bundle | API test |
| Inspection UI | `GET /runs/{run_id}/inspect` renders a responsive standalone page | API and rendering tests |
| Injection safety | Untrusted claim, source-title, excerpt, and verifier text is HTML-escaped | malicious-content test |

## Status meanings

| Status | Meaning |
| --- | --- |
| `linked` | Citations exist and a visible excerpt supports a recognized policy or meets the overlap threshold for other claims |
| `weak_match` | Citation IDs exist, but overlap is low or policy support is missing or out of scope |
| `uncited` | The claim contains no inline source ID |
| `unknown_source` | At least one cited ID is absent from the collected source list |
| `flagged` | Evidence contradicts the claim or a verifier raised a medium/high issue |

The summary reports citation coverage and lexical-link rate. These are deterministic audit metrics,
not factual correctness scores. A source can repeat the same false statement, and paraphrases can
have low lexical overlap despite being valid. The independent verifier and human review remain the
semantic controls.

## Inspect a completed run

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn deep_research_agent.api:app --reload
```

Open a structured evidence bundle:

```text
http://127.0.0.1:8000/runs/<run_id>/evidence
```

Open the human-readable page:

```text
http://127.0.0.1:8000/runs/<run_id>/inspect
```

For a background task, wait until `GET /jobs/<run_id>` reports `completed`; the task ID and report
ID are the same.

## Implementation notes

The extractor is local and deterministic. It consumes no search credits and makes no model calls.
English content uses normalized terms; Chinese content uses character bigrams after removing a
small stop-character set. Excerpts are limited to 360 characters. Code blocks and Markdown tables
are excluded because they frequently contain examples rather than factual prose claims.

Version `lexical-policy-v4` attaches citation groups after a sentence to that sentence,
including groups on a separate, adjacent line and Chinese punctuation. A claim-specific verifier
warning must match the claim text and its citation, when the warning names one. Source-led prose
such as `[S1] and [S2] are tutorials` keeps the markers with its own statement. Unassigned
warnings remain visible in the API and inspector. Older evidence maps are rebuilt in memory from
the original report on read.
