# Adaptive word and character retrieval routing

Keep the word-BM25 baseline. No frozen challenger passed the combined validation and exploratory confirmation gates. Two matched-random runs found the same validation policy with a 0.43 pp robust-utility gain and all point-estimate gates met. Its worst-case missing-grade macro difference was −0.96 pp, which kept it from selection. It subsequently exceeded the switch ceiling and lost 16.67 pp on LongMemEval abstention.

The closest confirmation candidate ran character retrieval when the word packet covered more than 75% of the distinct query terms and the alternative evidence grew by at most 128 UTF-8 bytes. It met every confirmation gate except switch frequency, using the alternate reader route on 322/532 requests, or 60.53%. Its validation reader spend was 10.51% above baseline and breached the 10% cap. Confirmation was exploratory because the public confirmation outcomes had been reported in the earlier experiment.

## Measured confirmation

Percentages use the same family, task, and history weighting as the earlier five-family experiment. Both retrieval arms used the seed reader. “Validation-best” and “Confirmation-best” in the table describe unconstrained utility. The latter is a retrospective result from an already frozen nominee.

| Utility | Word baseline | Validation-best GEPA | Confirmation-best AdaEvolve | Closest constrained random |
|---|---:|---:|---:|---:|
| LoCoMo | 54.50 | 58.11 | 58.11 | 58.78 |
| LongMemEval-S | 76.55 | 76.34 | 77.88 | 83.55 |
| BEAM 128K | 56.68 | 63.11 | 63.11 | 58.22 |
| MemoryAgentBench | 38.69 | 42.06 | 42.06 | 39.38 |
| Structured everyday | 85.89 | 85.43 | 85.89 | 85.89 |
| Family macro | 62.46 | 65.01 | 65.41 | 65.16 |
| Weakest family | 38.69 | 42.06 | 42.06 | 39.38 |
| Robust utility | 57.71 | 60.42 | 60.74 | 60.01 |
| Switch rate | 0.00 | 89.47 | 82.52 | 60.53 |
| Settled reader USD | 0.076629 | 0.080703 | 0.080070 | 0.080215 |

All frozen challengers exceeded the 60% confirmation switch gate. Switching fractions ranged from 60.53% to 89.47%, despite reaching at most 69.49% in validation. Eight of the nine method/seed nominees also lost LongMemEval abstention accuracy from 11/12 to 9/12. The random nominee that narrowly exceeded the switch ceiling preserved 11/12. These repeated failures include duplicate policy nominees.

## Search and evidence

- One serving policy takes only numeric features computed from the eligible history, query and rank lists. The three signals are top-eight rank-membership Jaccard disagreement, uncovered query-token fraction in the word packet, and the second-to-first word score ratio. Each can activate above or below one of six thresholds, with one of five per-request caps on incremental evidence bytes. The reader prompt and evidence ceiling were fixed at the prior seed prompt and 4 KiB. The computed features never use dataset or task IDs, labels, or post-answer prices. IDs bind local feature receipts to the matching archived requests only.
- GEPA, pinned SkyDiscover AdaEvolve and random each evaluated 24 policies per seed across three matched seeds. They covered 122 of 180 programs and 78 distinct training dispatch vectors. GEPA and AdaEvolve reached 56.33% gated training robust utility in all three runs. Random reached 54.53%, 54.53%, and 54.54%. Neither optimizer established a validation-selected, confirmation-eligible improvement.
- The same 154 training, 236 validation, and 532 confirmation examples span 42, 48, and 136 within-family history groups with zero cross-fold case or group overlap. Both reconstructed packet hashes matched their exact historical receipts for all 922 examples. The saved grades use the bounded V2 synthetic correction. Raw synthetic responses were unavailable for broader regrading. There were no hosted calls.
- The router computes both local rankings and both candidate packets to make its decision. On the confirmation roster, batch-amortized dual ranking took approximately 5.94 ms p50 and 60.38 ms p95 per case. Both packet builds and feature extraction took 0.31 ms p50 and 0.67 ms p95 with the rankings present. These local diagnostics do not isolate incremental cost versus a word-only index or represent online request latency. The common 60% gate measures realized switches on a panel. The per-request evidence allowance does not enforce a global production switch rate.

From the benchmark root, run the search, then confirmation. The original pinned public files and shared metering ledger must be locally available.

~~~powershell
.venv/Scripts/python.exe -B -m gluomem_bench.optimization.unified_search_adaptive search
.venv/Scripts/python.exe -B -m gluomem_bench.optimization.unified_search_adaptive confirm
~~~

[Protocol](protocol.md) · [Search and validation](search-results.json) · [Freeze](freeze.json) · [Exploratory confirmation](confirmation.json)
