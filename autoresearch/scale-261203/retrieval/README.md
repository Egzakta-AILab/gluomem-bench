# Scaled passage retrieval

Both GEPA seeds selected the same 96-candidate hybrid. It combines character, word, phrase and contextual lexical signals, then packs by score per byte and marginal query-word coverage. The selected version uses no adjacent-turn expansion or source penalty. The short reader stayed fixed.

| Discovery method | Seed 42 | Seed 187 | Distinct configurations across seeds |
| --- | ---: | ---: | ---: |
| GEPA | 61.47% | 61.47% | 23 |
| SkyDiscover AdaEvolve | 60.72% | 60.60% | 29 |
| Seed plus uniform random | 60.52% | 60.52% | 27 |

Each run evaluated 16 distinct policies under the same budget. The six runs exercised 69 unique configurations across the 216-policy search space. The 2,143 discovery questions covered 363 source contexts. Of those, 2,021 questions in 336 source contexts contributed to the extractive proxy. The validation panel covered 392 questions across 87 contexts, of which 383 in 84 contexts contributed proxy scores. The per-task counts and overlap audit are in [audited coverage](audited-coverage.json). The frozen selection and per-method trace are in [the freeze](freeze.json) and [search summary](search-summary.json).

| Local proxy | Frozen hybrid | Fixed character density | Fixed best turns |
| --- | ---: | ---: | ---: |
| Development validation macro | 70.22% | 71.12% | 44.87% |
| Transfer macro | 68.39% | 67.63% | 61.49% |
| Transfer LoCoMo | 63.06% | 62.32% | 62.16% |
| Transfer LongMemEval-S disjoint | 86.07% | 81.34% | 80.36% |
| Transfer BEAM-128K | 56.09% | 59.67% | 49.06% |
| Transfer MemoryAgentBench | 68.35% | 67.20% | 54.36% |

Full local transfer packed all 3,376 held-history questions across 178 source contexts. The extractability proxy scored 1,860 questions across 162 contexts. The hybrid gained 0.76 points over character density on this proxy while losing 3.57 points on BEAM. The candidate trailed character density in development validation by 0.90 points. The [transfer results](transfer.json) are a retrieval diagnostic alongside the separate answer trial.

The answer confirmation has 192 questions, 48 in each of the four public corpora. It spans 77 source contexts and 58 corpus-local history groups. The recorded prior-answer artifacts and shared provider ledger contain none of these exact IDs. Forty-six questions are from groups absent prior hosted-answer records, including 43 LongMemEval questions and three MemoryAgentBench questions. Sixty-six IDs were also absent from the wider existing local-artifact scan. This study's discovery and validation have zero normalized-question or source-group overlap with confirmation. The local transfer shares held histories but includes different questions. See the [exposure audit](exposure-audit.json) and [answer plan](answer-plan.json).

## Native answer confirmation

Character density scored **64.35%**, best turns **61.24%**, and the frozen hybrid **58.24%**. The hybrid difference against character density was **−6.11 points** with a paired history-bootstrap 95% interval of **−10.11 to −2.30** points. Against best turns it was **−3.01 points**, interval **−7.51 to +1.22**. The complete-pair estimates match the missing-as-zero estimates. The local extraction gain therefore did not predict improvement in native answers.

| Native score | Frozen hybrid | Fixed character density | Fixed best turns |
| --- | ---: | ---: | ---: |
| LoCoMo | 56.39% | 68.18% | 72.02% |
| LongMemEval-S disjoint | 69.21% | 77.94% | 79.63% |
| BEAM-128K | 63.59% | 65.42% | 45.41% |
| MemoryAgentBench | 43.75% | 45.83% | 47.92% |
| Equal-corpus macro | 58.24% | 64.35% | 61.24% |
| Reader tokens | 233,354 | 237,231 | 220,354 |
| Reader cost | $0.034951 | $0.035138 | $0.028102 |
| Reader plus grader cost | $0.062298 | $0.061288 | $0.053648 |
| Unjudged | 1 | 0 | 0 |

The run dispatched all 576 planned readers and 1,040 native grader calls. All receipts settled. Total spend was **$0.177234**. One BEAM answer from the hybrid lacked a usable native grade. The panel includes five BEAM and nine LongMemEval cases flagged for abstention. The hybrid tied the character control on BEAM abstention and gained one correct LongMemEval abstention (11.11 points). The 43 LongMemEval questions from history groups absent prior hosted records still favored character density by 9.30 points in question-weighted scoring. The three history-fresh MemoryAgentBench cases tied. The small number of history groups for LoCoMo and BEAM limits within-family generalization.

[Paired utilities, subgroup results, uncertainty, and token and cost accounting](answer-report.json) · [Reader receipt audit](reader-receipt-audit.json)

### Offline failure attribution

A conservative literal check applied to 16 of the 192 questions. It required a short extractive reference found in exactly one annotated turn and absent from the question. Among below-full native scores, the packet omitted that literal in 3 of 85 hybrid outcomes, 3 of 79 character-density outcomes, and 1 of 84 best-turn outcomes. The remaining 82, 76, and 83 outcomes were outside the check's scope. No below-full score in the eligible subset retained the complete answer-bearing turn, so the audit cannot estimate a reader-error rate. The hybrid scored lower than character density on 23 of 191 complete pairs. In one LongMemEval single-session case, the hybrid omitted the literal while character density retained the annotated turn. The other 22 losses remain unattributed. The separately unjudged BEAM outcome was excluded from these complete pairs. Exact containment neither establishes sufficient context nor excludes paraphrased evidence. [Audit counts and hashed examples](failure-audit.json)
