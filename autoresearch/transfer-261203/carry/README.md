# Frozen retrieval transfer

Keep the word baseline. The frozen `random_10943` router took the word path on all 84 new synthetic questions, yielding the same 71 exact successes and 87.32% task-and-history-weighted utility. On the combined 532-question panel, its robust utility was 2.30 percentage points above word, but it switched on 322 requests (60.53%) and exceeded the frozen 60% ceiling. All 322 switches came from the reused public rows. The forward score is partly archival evidence because the 448 public outcomes were seen in the earlier experiment.

| Policy | Fresh exact | Fresh utility | Fresh switches | Fresh reader USD | Forward macro | Forward robust | Forward switches | Forward reader USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Word | 71/84 | 87.32% | 0/84 | 0.002275 | 62.75% | 57.94% | 0/532 | 0.076538 |
| Always character | 72/84 | 87.67% | 84/84 | 0.002406 | 65.76% | 61.02% | 532/532 | 0.079806 |
| Frozen adaptive | 71/84 | 87.32% | 0/84 | 0.002275 | 65.45% | 60.24% | 322/532 | 0.080124 |

Character had two fresh paired gains, one paired loss and 81 ties against word. Both had 18/19 correct unknown slots, one unsafe fill and zero known stale or withdrawn values emitted. Word had one false abstention, while character had zero. Always character also failed the existing LongMemEval-S abstention floor on the forward panel. The archived public grades include seven unmatched grades in each paired challenger comparison, retained in the evaluation.

The exact archived chronology and reader were reused. The request appends the supplied JSON fields, plus the original ordinary-answer hint for ordinary requests. Routing uses the frozen rounded word coverage gap below 25 with character evidence growth capped at 128 UTF-8 bytes. The gap on the new panel ranged from 35 to 90 with a median of 67. The local batch-amortized dual-rank and packet build diagnostic was 0.151 ms p50 and 0.227 ms p95. That diagnostic does not isolate incremental work against word-only serving.

Only the 84 fictional histories were sent, once per arm, to the pinned DeepSeek student through OpenRouter with data collection denied. All 168 completed calls were centrally metered, settling $0.004681 for 32,728 tokens with zero outstanding holds. One sandboxed attempt produced 101 DNS failures before connection and 67 local cap rejections. The DNS receipts were retained and their reservations closed at zero only after matching their exact case and arm to the pre-dispatch failures. The same frozen run then completed with network access and a $0.59 cap.

`plan.json` binds the corpus, gold, routes, reader configuration and request payload hashes to the run fingerprint. `fresh-receipts.jsonl` has response grades and evidence hashes. `fresh-routing.json` has features and selected arms. `results.json` has paired results, detailed score cells and costs. `recover.py report` recomputes the results from scored receipts and the central ledger and excludes reconciled DNS reservations.
