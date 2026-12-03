# Targeted temporal diagnostic

The frozen prior-version lookup missed all 16 alternate phrasings for a superseded record. It added older passages to two requests for the current record after matching “old rehearsal slip” and “an earlier copy.” Both readers still picked the correct current value in those two cases. This separately authored diagnostic targeted temporal routing after the primary transfer experiment. [Fixture manifest](../../time-stress/manifest.json) · [Frozen trial candidate](../freeze.json) · [Stress execution freeze](manifest.json)

| Caller intent | Requests | Incumbent | Prior lookup | Compact reader | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Superseded record | 16 | 0 | 0 | 0 | 0 |
| Current record | 8 | 8 | 8 | 8 | 8 |
| Completed or surviving event | 16 | 16 | 16 | 16 | 16 |
| Explicit current instruction | 8 | 5 | 5 | 8 | 8 |
| Withdrawn record | 8 | 8 | 8 | 7 | 7 |
| **Total** | **56** | **37** | **37** | **39** | **39** |

The compact reader recovered three explicit overrides and returned a tunnel from a separate completed event when the withdrawn-record request called for null. The packet contained zero withdrawn historical witnesses for that question. [Scores](fresh/scores.json) · [Paired summary](fresh/summary.json) · [Reader responses](fresh/responses.jsonl)

A separate local replay forced the native `include_history` option for the original request, subject and fields. It found the prior witness on 10 of 16 asks. On the other six, the original passage used different subject wording. The scoped lineage expansion, given an evaluator-selected chain handle, recovered all 16. Both explicit native views exposed zero withdrawn witnesses across all eight checks. The exact-lineage results establish availability when the caller has the right record handle. Automatic serving must still infer when to look for a past record and match the record to the subject. [Explicit native history audit](explicit-history-audit.json)

The hosted run used 116 distinct no-collection DeepSeek V4.1 Flash calls for $0.004380, with every receipt settled. This brings the broader action tests to 417 settled requests and $0.020407. The earlier DNS failure still accounts for $0.629454 in retained reservations. [Usage](usage.json) · [Primary experiment](../README.md)
