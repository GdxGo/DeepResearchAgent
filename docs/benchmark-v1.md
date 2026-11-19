# Review set v1 results · 2026-11-19

The pilot ran 10 questions per profile with `deepseek-flash` and Tavily. The same questions,
budget, and model settings were used in all three profiles. Each question was run once.

| Profile | Runner pass | Mean proxy | Reference facts | Mean tokens | Median / P95 wall time | Searches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` | 5/10 | 0.8179 | 20/30 | 6,540 | 13.16 / 15.65 s | 20 |
| `no_verification` | 10/10 | 0.8509 | 26/30 | 4,569 | 11.02 / 16.08 s | 20 |
| `one_shot` | 10/10 | 0.8742 | 25/30 | 1,212 | 4.79 / 6.19 s | 10 |

The runner uses semantic citation checks in `full` and structural citation checks in the other
profiles. The proxy omits semantic checks for comparison. Reference facts are a separate
assistant-led review against the three checklist items per case. The reviewer saw answers
shuffled within each case and checked the original official references. These scores record
which facts were correctly stated. They are not independent human ratings or citation support
scores. A correct fact may still lack a usable citation.

All 93 webpage fetches were blocked by the public-address check in this environment. The model
worked from search snippets throughout the pilot. The experiment used only one round, so `full`
could flag problems but could not repair them with further retrieval. On these short questions,
`one_shot` used 81.5% fewer tokens than `full`, while `no_verification` stated the most reference
facts. Live search results differed between profiles. These observations are limited to this
sample and should be replicated with full page retrieval and longer research tasks.

## A failure worth inspecting

On `git-revert-commit`, both `full` and `no_verification` explained how a revert preserves
history, but they omitted the effect of `--no-commit` and did not cite the official manual.
`full` flagged the source mismatch, while `no_verification` passed its structural check.
`one_shot` found the official Git manual and covered all three facts. This case distinguishes
retrieval quality, answer completeness, and the ability to detect a citation problem.
The reference is [git-revert](https://git-scm.com/docs/git-revert).

## Checklist scores by case

Each digit is the score for the corresponding `review.facts` entry in the dataset. Equivalent
wording counts. A stated correct fact counts even when the answer labels its source as unofficial.
Leaving the fact unresolved or omitting a required qualifier scores zero.

| Case | `full` | `no_verification` | `one_shot` |
| --- | --- | --- | --- |
| `git-reset-modes` | `111` | `111` | `111` |
| `git-revert-commit` | `110` | `110` | `111` |
| `git-pull-rebase` | `110` | `110` | `110` |
| `git-ff-only` | `011` | `011` | `011` |
| `python-gather-errors` | `110` | `111` | `111` |
| `python-wait-for-timeout` | `111` | `111` | `011` |
| `python-pure-path` | `000` | `111` | `111` |
| `sqlite-wal-concurrency` | `111` | `111` | `111` |
| `sqlite-transaction-modes` | `101` | `110` | `010` |
| `sqlite-foreign-key-enforcement` | `100` | `111` | `111` |

## Reproduce

Dataset: [`review-set-v1.jsonl`](../data/evals/review-set-v1.jsonl). SHA-256 recorded by the
experiment: `984f00c68ad57806522812941d721a075d30f4e7be0c73b43bdcffaffa7d0091`.
Comparison ID: `ablation-20261119T071917Z-270585e0`. The manifest records the dirty local
worktree during the experiment. Future live runs will use the search results available then.

Set the DeepSeek/Tavily credentials locally using the README and run the following in PowerShell.

```powershell
$env:DRA_OPENAI_MODEL = 'deepseek-flash'
$env:DRA_REASONING_EFFORT = 'none'
$env:DRA_PLAN_MAX_OUTPUT_TOKENS = '768'
$env:DRA_ANALYSIS_MAX_OUTPUT_TOKENS = '768'
$env:DRA_REPORT_MAX_OUTPUT_TOKENS = '768'
$env:DRA_VERIFICATION_MAX_OUTPUT_TOKENS = '1024'
$env:DRA_ANALYSIS_EVIDENCE_CHARACTERS = '5000'
$env:DRA_REPORT_EVIDENCE_CHARACTERS = '6000'
$env:DRA_VERIFICATION_EVIDENCE_CHARACTERS = '6000'
$env:DRA_PER_SOURCE_EVIDENCE_CHARACTERS = '2000'
uv run deep-research-eval data/evals/review-set-v1.jsonl `
  --output-dir data/evaluations/review-set-v1 `
  --profiles full no_verification one_shot `
  --max-iterations 1 --max-results 2 --max-search-queries 2 `
  --max-total-sources 4 --max-model-calls 4 --max-elapsed-seconds 60
```

The pilot recorded 80 model calls, 50 logical searches and 123,208 tokens. The raw reports remain
in the ignored local data directories. This page contains the aggregate results and review notes.
