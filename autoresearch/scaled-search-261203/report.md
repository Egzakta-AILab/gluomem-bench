# Scaled retrieval and outcome campaign

Receipt status is **complete**. Ledger scope covers 640 distinct dispatched questions against the 640-question limit. 640 questions have at least one positive receipt charge. 0 questions have a pending reservation.

## Annotated retrieval proxy

952 training questions and 171 distinct effective policies. These scores measure retrieval evidence before the reader answers.

| Nominee | Ranker | Packing | Depth | Robust proxy utility |
|---|---|---|---:|---:|
| base | word | rank | full | 44.11% |
| manual | word_char | rank | 160 | 41.98% |
| random | all | density | 160 | 55.99% |
| gepa | char | density | full | 55.31% |
| ada | all | density | 400 | 54.86% |

| Search method | Seed 42 | Seed 187 |
|---|---:|---:|
| random | 55.31% | 55.99% |
| gepa | 55.31% | 55.31% |
| ada | 46.14% | 54.86% |

## Validation

128 planned questions across 36 source groups.

| Candidate aliases | Usable grades | Native macro Δ (pp) | Robust Δ (pp) | W / T / L | Reader tokens | Reader spend (USD) | Reader p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 126/128 | — | — | — | 159,996 | 0.022494 | 985 / 3900 |
| manual | 127/128 | 0.39 | 0.44 | 8 / 112 / 6 | 157,558 | 0.024057 | 981 / 2900 |
| random | 127/128 | 6.18 | 4.73 | 13 / 108 / 5 | 169,174 | 0.026033 | 1056 / 3800 |
| gepa | 126/128 | 1.27 | 1.08 | 15 / 101 / 10 | 173,903 | 0.031660 | 1379 / 6272 |
| ada, rank_only | 127/128 | 3.51 | 2.81 | 15 / 100 / 11 | 164,133 | 0.026005 | 1025 / 3202 |
| reader_only | 127/128 | 2.39 | 1.99 | 5 / 117 / 4 | 165,755 | 0.025170 | 1049 / 3444 |

## Confirmation

448 planned questions across 124 source groups.

| Candidate aliases | Usable grades | Native macro Δ (pp) | Robust Δ (pp) | W / T / L | Reader tokens | Reader spend (USD) | Reader p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 443/448 | — | — | — | 547,167 | 0.074263 | 883 / 3342 |
| random | 440/448 | 2.77 | 1.05 | 68 / 328 / 44 | 584,988 | 0.085524 | 956 / 3969 |
| gepa | 438/448 | 2.58 | 0.94 | 69 / 327 / 42 | 600,345 | 0.095981 | 1149 / 4503 |
| ada | 442/448 | 3.88 | 3.61 | 67 / 332 / 42 | 562,136 | 0.077400 | 836 / 3707 |

## Validation selection

Validation selected random. Confirmation missed missing outcomes cannot reverse macro, missing outcomes cannot reverse robustness, no family drops over 5pp, reader spend growth at most 10pct.

## Paired confirmation results by benchmark

| Candidate aliases | Benchmark | Paired grades | Paired groups | Δ (pp) | W / T / L | Missing pairs |
|---|---|---:|---:|---:|---:|---:|
| random | beam_128k | 108/112 | 8/8 | 7.42 | 32 / 59 / 17 | 4 |
| random | locomo | 112/112 | 2/2 | 5.94 | 17 / 87 / 8 | 0 |
| random | longmemeval_s_disjoint | 112/112 | 110/110 | 1.54 | 13 / 90 / 9 | 0 |
| random | memoryagentbench | 108/112 | 4/4 | -3.82 | 6 / 92 / 10 | 4 |
| gepa | beam_128k | 105/112 | 8/8 | 6.92 | 35 / 56 / 14 | 7 |
| gepa | locomo | 112/112 | 2/2 | 0.13 | 12 / 90 / 10 | 0 |
| gepa | longmemeval_s_disjoint | 112/112 | 110/110 | 4.67 | 15 / 87 / 10 | 0 |
| gepa | memoryagentbench | 109/112 | 4/4 | -1.39 | 7 / 94 / 8 | 3 |
| ada | beam_128k | 108/112 | 8/8 | 6.98 | 29 / 63 / 16 | 4 |
| ada | locomo | 112/112 | 2/2 | 3.61 | 15 / 87 / 10 | 0 |
| ada | longmemeval_s_disjoint | 112/112 | 110/110 | 1.29 | 15 / 85 / 12 | 0 |
| ada | memoryagentbench | 109/112 | 4/4 | 3.63 | 8 / 97 / 4 | 3 |

The JSON report contains the per-task contrasts, missing-outcome bounds, source-group sensitivity, and separate reader, grader and teacher usage.
