# Adaptive fixed-rank reader reflection

The retrieval policy, reader SKU and native grader stayed fixed. The recovery reused the same discovery, validation and confirmation roster and thresholds from [freeze.json](freeze.json).

The first run exceeded its attempt limit after a post-settlement metering bug triggered GEPA retries. It dispatched 9 teacher requests against 2 allowed, produced no selectable prompt and asked no benchmark question. Eight receipts settled at a $0.090108 ceiling with $0.014407 estimated standard charges. A $0.313159 pending hold remains included in the total cap. [Incident and receipt reconciliation](aborted-result.json)

## Recovery discovery

| Configuration | Robust utility | Native macro |
|---|---:|---:|
| Cached strongest | 0.52157 | 0.60613 |
| Cached matched random | 0.49204 | 0.58171 |
| Mutation 1 | 0.50107 | 0.59300 |
| Mutation 2 | 0.48087 | 0.56775 |

The matched cached controls required no additional provider calls. See the [paired discovery contrasts](recovery/discovery-paired-controls.json).

Neither scored mutation beat the seed on the frozen robust discovery objective. The predeclared rule therefore selects the seed.

The recovery initially applied the robustness formula twice to the cached seed, which incorrectly triggered validation dispatch. The runner was stopped after 37 existing validation questions were dispatched and 35 grade receipts were recorded. Those results are excluded from inference. Validation added $0.008089 in settled cost and $0.630990 in pending holds. No confirmation request was dispatched. The [corrected replay](recovery/result.json) records the excluded question keys and preserves the original receipts.

## Marginal recovery usage

| Role | Requests | Input / output tokens | Settled cost or ceiling (USD) | p50 / p95 (ms) |
|---|---:|---:|---:|---:|
| teacher | 2 | 3,693 / 373 | 0.023389 | 6307 / 7014 |
| reader | 165 | 209,598 / 20,744 | 0.034959 | 1228 / 3252 |
| grader | 298 | 138,401 / 10,391 | 0.020272 | 603 / 1934 |

Combined reflection accounting remains within $1.55 with $0.168728 settled and $0.944149 held. The controls reuse nonconcurrent provider receipts. [Combined audit](combined-usage-audit.json)
