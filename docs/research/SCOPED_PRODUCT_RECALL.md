# Scoped product recall

The embedded GluoMem SDK returned the exact verified source in 12 of 12 reads with both the default `k=10` and the opt-in `k=8`. For those paired reads, `k=8` reduced estimated SDK payload tokens by 16.3% and estimated rendered source tokens by 17.4%. The evidence supports trying `k=8` as a per-request control on this workload. The tighter caps missed answers when same-topic checklist and administrative records ranked above the source.

| Request | Verified source lookup | SDK payload estimate | Rendered source estimate |
| --- | ---: | ---: | ---: |
| `k=10` | 12/12 | 43,809 | 7,577 |
| `k=8` | 12/12 | 36,663 | 6,255 |
| `k=3` | 2/12 | 14,846 | 2,559 |
| `k=1` | 0/12 | 5,522 | 870 |

The script writes six invented SQLite histories in order through `EmbeddedMemoryClient.ingest_event`. After reading the original event, it writes a higher revision, reads the revised event, retracts the source, and reads again. Each history includes same-topic distractors, an out-of-window event, and a document at each of the three separate scope boundaries. Positive control reads confirm those records exist. Successful lookup requires the exact source passage and its event ID, revision, source reference, message ID, author role, participant and timestamp.

Each arm passed all 18 read checkpoints for scope isolation, the event window, exclusion of the older verified witness, and source retraction. The full SDK response still contained the old frame text in all six revision-2 reads at both `k=10` and `k=8`. Source verification checks event revision while recall eligibility checks frame lifecycle. For a source lookup, consuming only the verified source rendering avoids presenting the older unsupported frame as evidence.

The SDK contract uses `correct_memory(..., retain_history=True)` for a change to a fact. In a separate control for each of the six histories, explicit correction returned the new frame on recall, kept old text out of current recall and ordinary source expansion, and preserved the old verified quote in explicit history expansion. A second control attached two independent witnesses to the same frame. After revising one source, all six runs retained the original frame with the unaffected witness. These controls show why hiding every frame linked to an older source revision would remove independently supported claims. [Product contract](https://github.com/UkisAI-Egzakta/GluoMem/blob/4f210b825b80825454ff908bbfbe2328acae476c/docs/structured-extraction.md#reading-sources-and-handling-changes)

Both token totals cover the 12 original and revised reads. The full response estimate uses SDK serialization with `latency_ms` removed. The source estimate uses the product's formatted source evidence. Both use GluoMem's UTF-8 byte-count estimator. This offline run uses the local write fallback and mock embeddings. It measures deterministic quote lookup, with no downstream answer grader or provider token counts. The six histories give no estimate of performance on broader traffic.

Run from the parent workspace with the GluoMem virtual environment. [Script](scoped-product-recall.py) · [Per-read receipt](scoped-product-recall.json)

```powershell
GluoMem/.venv/Scripts/python.exe -B gluomem-bench/docs/research/scoped-product-recall.py --output gluomem-bench/docs/research/scoped-product-recall.json
```
