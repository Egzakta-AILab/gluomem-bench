# Frozen MiniLM prospective comparison

The reader, grader and 4 KiB packet cap match the canonical BASE control. The comparison reuses its provider-matched, nonconcurrent receipts. The checkpoint ran locally. The frozen roster and gate are recorded in [freeze.json](freeze.json).

Validation did not pass the predeclared gate. The 448 confirmation cases were not dispatched for MiniLM. Validation remains exploratory.

## Validation

126/128 usable matched grades. Native macro +0.14 pp versus BASE. Robust objective -0.20 pp. Missing-utility bounds for native macro -2.12 to +1.00 pp.

| Family | Usable / planned | Groups paired / planned | Native Δ (pp) | Win / tie / loss |
|---|---:|---:|---:|---:|
| beam_128k | 30/32 | 2/2 | +6.23 | 5 / 22 / 3 |
| locomo | 32/32 | 1/1 | +6.25 | 3 / 28 / 1 |
| longmemeval_s_disjoint | 32/32 | 31/31 | -11.90 | 1 / 27 / 4 |
| memoryagentbench | 32/32 | 2/2 | +0.00 | 0 / 32 / 0 |

| Arm | Role | Requests | Input / output tokens | Receipt cost (USD) | p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|
| baseline | reader | 128 | 147,805 / 12,191 | 0.022494 | 985 / 3900 |
| baseline | grader | 206 | 92,599 / 7,684 | 0.016571 | 669 / 1962 |
| dense | reader | 128 | 148,164 / 11,584 | 0.026130 | 995 / 2899 |
| dense | grader | 207 | 101,528 / 8,662 | 0.018933 | 714 / 1860 |

Local retrieval took 41.65s wall and 155.14s process CPU for 128 questions, including 3.58s for lexical index/query and 38.00s for MiniLM encoding. Provider percentiles above exclude this batch preparation.

The combined campaign had 192 distinct dispatched questions against the 640 cap at audit time. The dense lane used 128 already-frozen question IDs.
