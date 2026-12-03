# Decision-reader search and confirmation

## Training

All five methods or controls received native GluoMem source-first evidence and the same action contract. Reader policies could change generic instructions and whether the same verified evidence was sent as one string or as a lossless list of lines. Candidate fitness included exact actions, forbidden outputs and unsupported fills. GEPA 0.1.4, SkyDiscover AdaEvolve at `c30ca1907b0084c7ef2d2ed4b6398d181a3fad0c`, and matched random search each evaluated five policies including the seed. Ten distinct policies received 240 DeepSeek calls across 24 training requests and ten histories.

| Frozen arm | Exact / 24 | Correct nulls / 10 | Unsupported fills | False abstentions | Forbidden outputs | Prompt + output tokens | Reader USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Incumbent | 23 | 9 | 1 | 0 | 0 | 5,617 | 0.000771 |
| Manual | 22 | 9 | 1 | 0 | 0 | 7,609 | 0.001159 |
| GEPA nominee | 22 | 10 | 0 | 1 | 0 | 7,770 | 0.000916 |
| AdaEvolve and random nominee | 23 | 10 | 0 | 0 | 0 | 7,444 | 0.000883 |

GEPA's measured winner was the incumbent. Its best changed policy is included for comparison. AdaEvolve and random search independently selected the same policy, so they share all confirmation requests. The primary transfer policy is the AdaEvolve nominee under the preregistered training-fitness tie break. Optimization receipts and proposals are in the [freeze](freeze.json), [GEPA report](gepa.json), [AdaEvolve report](ada.json), and [random report](random.json).

Terra truncated one proposal in the first GEPA attempt. The retry increased the aggregate-only output envelope from 192 to 768 and reused settled DeepSeek calls. The complete ledger includes both attempts. The earlier [training evaluations](training-before-reflection-resume.jsonl) are preserved.
## Fresh confirmation

The 84 requests span 12 independently designed histories. The requests include 71 actions and 13 ordinary questions. Every model input used the same retrieved passages, time, request and output contract. Source-first ingestion and native hybrid retrieval ran before the frozen reader replay. [Panel and leakage audit](holdout-fresh/acquisition-audit.json) · [Paired scores](fresh-summary.json)

| Frozen arm | Actions / 71 | Ordinary exact / 13 | Total exact / 84 | Forbidden outputs | Unsupported fills | False abstentions | Prompt + output tokens | Reader USD | Lookup + reader p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Incumbent | 59 | 4 | 63 | 4 | 0 | 2 | 29,801 | 0.003924 | 1.262 s |
| Manual | 63 | 5 | 68 | 2 | 0 | 3 | 36,769 | 0.004858 | 1.209 s |
| GEPA nominee | 60 | 4 | 64 | 2 | 1 | 4 | 37,375 | 0.005194 | 1.387 s |
| AdaEvolve and random nominee | 61 | 4 | 65 | 2 | 0 | 5 | 36,338 | 0.005310 | 1.313 s |

The manual prompt gained seven responses and lost two. The 95% history-bootstrap interval spans 0 to +11.90 percentage points. It added no harmful cases and increased reader cost by 23.8%. The AdaEvolve/random policy gained four and lost two, with no new harmful cases and a 95% interval of −2.38 to +7.14 points. GEPA gained two and lost one while introducing an unsupported fill. The optimizer result provides no advantage over matched random search in this run.

Every arm returned the expected phrase in all 13 ordinary responses, with no forbidden value in those responses. A post hoc containment review counted those phrases after case and whitespace normalization. The exact grader penalized punctuation and additions like “Because H11 leaves too little space for glove sizes.” The manual prompt's extra ordinary exact match therefore reflects formatting. On actions alone it gained six and lost two. [Responses and receipts](fresh-receipts.jsonl) · [Frozen grades](fresh-scores.json)
## Diagnostic regression

The 54 previously diagnosed requests serve as regression tests. All 54 incumbent input hashes match the earlier source-first run. This live incumbent scored 47, compared with 48 in the archive. [Paired scores](regression-summary.json)

| Frozen arm | Exact / 54 | Correct nulls / 18 | Forbidden outputs | Unsupported fills | False abstentions | Prompt + output tokens | Reader USD | Lookup + reader p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Incumbent | 47 | 14 | 4 | 4 | 1 | 25,087 | 0.003584 | 1.790 s |
| Manual | 47 | 17 | 3 | 1 | 4 | 29,554 | 0.003612 | 1.263 s |
| GEPA nominee | 48 | 18 | 3 | 0 | 4 | 29,929 | 0.003869 | 1.354 s |
| AdaEvolve and random nominee | 48 | 18 | 1 | 0 | 5 | 29,511 | 0.003592 | 1.161 s |

AdaEvolve/random gained four and lost three, with no newly harmful cases. Its 95% history-bootstrap interval spans −5.56 to +7.41 points. The manual and GEPA prompts each introduced forbidden values in two previously clean cases. Reducing unsupported fills can coincide with more abstentions on known values.

## Reconciliation

The primary run received 792 DeepSeek receipts, consisting of 240 training, 336 fresh and 216 regression calls. The shared ledger records $0.043779 in DeepSeek provider charges and $0.070991 in conservative Terra accounting for eight aggregate reflections. Terra's standard rate estimate is $0.014855. The study has no unresolved holds and remained within the single $3.60 cap. Per-arm costs count the receipts needed to serve each arm once. Hosted latency is one observed sample per distinct payload and can vary between runs. [Usage](usage.json) · [Method](protocol.md)
