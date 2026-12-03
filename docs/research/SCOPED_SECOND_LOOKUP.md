# Bounded second-query source lookup in the embedded SDK

In eight invented multi-turn histories, a single scoped recall at depth 8 found exact fact sources in 3 of 6 answerable cases. The depth-6 seed plus an optional depth-2 follow-up found none. The follow-up never fired in these histories because the seed never surfaced a source containing an eligible new named entity. The separate branch control executed both calls and returned the same two source quotes as the single recall.

| Arm | Exact fact | Exact intermediate source | SDK calls | SDK bytes | Estimated SDK tokens | Source bytes | Estimated source tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single recall, depth 8 | 3/6 | 2/7 | 8 | 91,369 | 22,846 | 14,712 | 3,680 |
| Seed alone, depth 6 | 0/6 | 0/7 | 8 | 69,243 | 17,314 | 11,098 | 2,777 |
| Seed plus optional depth-2 recall | 0/6 | 0/7 | 8 | 69,243 | 17,314 | 11,098 | 2,777 |

The fixed read found both linked-entity facts, one of two corrected facts, and zero of two preference facts. It found an intermediate source in one correction and one preference history. Neither arm retrieved both the fact and the intermediate source in any answerable case. The seventh intermediate denominator is the link in the withdrawn case. The no-link case has no expected fact or intermediate source.

The policy starts with the same question as the fixed read. It takes up to two capitalized names or identifiers from ranked seed quotes that share a substantive query term, excluding names already in the question and names at the start of the quote. It issues one scoped follow-up with those names and deduplicates by event ID, revision, message ID, and exact quote. Coverage is scored from that source identity and exact verbatim text. Token estimates in the table use the SDK byte-based estimator. SDK totals count each response with latency removed. Source totals count the deduplicated formatted evidence.

Each history includes seven same-topic checklist turns. The fixture and lookup policy were fixed before scoring. After seeing zero follow-ups, a separate two-turn mechanical control without checklist turns exercised the second call. Its quote bytes stayed at 415 and serialized SDK bytes increased from 2,916 to 5,832. The stress cohort illustrates the seed-recall bottleneck under repeated topical distractors and mock embeddings. It gives no estimate of improvement once useful anchors are present in realistic traffic.

Every main-cohort arm passed the tenant, principal, and namespace isolation checks. Each cross-scope record was verified by a positive control in its own scope. Explicitly retracted outdated and withdrawn quotes were absent from rendered evidence for the audited checkpoints. This run uses real embedded ingestion, scope checks, recall, and source serialization with SQLite, offline mock embeddings, local extraction fallback, and no answer model. The no-link condition does not measure downstream abstention.

Run from the parent workspace. [Script](scoped-second-lookup.py) · [Receipt](scoped-second-lookup.json)

```powershell
GluoMem/.venv/Scripts/python.exe -B gluomem-bench/docs/research/scoped-second-lookup.py --output gluomem-bench/docs/research/scoped-second-lookup.json
```
