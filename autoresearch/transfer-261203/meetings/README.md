# QMSum meeting retrieval transfer

Native GluoMem recovered more of the source text in annotated spans than the unexpanded turn index, while the turn index reached an annotated span on more questions. The benchmark used two hash-selected specific questions with turn annotations from each of 35 QMSum test meetings. The source split is pinned to the official repository commit and verified by file hash. [Frozen roster](freeze.json) · [Official QMSum repository](https://github.com/Yale-LILY/QMSum/tree/83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e)

| Local evidence measure | Native hybrid | Unexpanded turn index |
| --- | ---: | ---: |
| Mean recall of annotated unique 5-grams | 37.1% | 24.8% |
| Mean share of mapped 5-grams inside annotations | 32.7% | 21.9% |
| Mean recall of annotated turns with unique 5-grams | 36.6% | 21.7% |
| Questions with an annotated passage hit | 48/70 | 59/70 |
| Questions with hits in every annotated span | 43/70 | 58/70 |
| Distinct mapped 5-grams outside annotations, summed by question | 20,026 | 26,383 |
| Mean packet size | 3,294 B | 3,799 B |
| Local lookup p95 | 10.39 ms | 0.50 ms |

Paired bootstrap intervals resampled meetings. The native advantage was 4.5 to 20.6 percentage points for annotated 5-gram recall and 3.9 to 17.6 for the mean share inside annotations. A broad span hit requires just one uniquely mapped five-word sequence. Outside-span text may still be relevant because human annotations are incomplete. The evidence metrics measure source recovery and annotation alignment. [Aggregate evidence metrics](summary.json) · [Per-question counts](evidence.json)

Both arms received the same 1,973,599 bytes of formatted transcript text from 20,718 turns. The native writer ingested 1,045 pages with a 2,100-byte page limit, local MiniLM, and no extraction model or cognify. The turn index reassembled the same bytes and used frozen unexpanded BM25. The native arm returned the verified raw passages from its normal hybrid ranking. Both reader packets had a 4,096-byte ceiling. Native synthetic ordering timestamps remained internal and neither reader saw synthetic meeting dates. Raw benchmark data and packets remain in the ignored workspace temporary directory. [Local build receipts](builds.json)

The local overlap audit found zero exact normalized question or transcript-unit hash matches against the LoCoMo, LongMemEval, BEAM and MemoryAgentBench data reachable through the earlier evaluation loader. Transcript units needed at least 12 tokens for the check, and the exact hashes cover whole units. Near duplicates, partial matches and model pretraining exposure remain outside the audit. [Overlap counts](overlap.json)

## Hosted summary evaluation

Both retrieval paths improved on the empty control. The native advantage in evidence recovery did not establish an advantage in answer quality on this panel.

| Measure | Native hybrid | Unexpanded turn index | Empty |
| --- | ---: | ---: | ---: |
| Mean blinded rubric score, out of 4 | 2.138 | 2.103 | 0.000 |
| Questions with a rubric grade | 65/70 | 68/70 | 70/70 |
| Mean rubric score with missing responses set to zero, all 70 | 1.986 | 2.043 | 0.000 |
| Mean local ROUGE-L F1, completed responses | 0.1762 | 0.1717 | 0.1317 |

Among the 64 complete native/turn pairs, the mean native advantage on the rubric was 0.078 points. The paired meeting-cluster 95% interval was −0.190 to +0.339 points. The native advantage in local ROUGE-L F1 was 0.0040 with interval −0.0077 to +0.0160. ROUGE-L here means longest-common-subsequence F1 over NFKC-normalized, casefolded word tokens without stemming. It measures lexical overlap, and even empty-evidence abstentions can share words with the reference. It is reported as a reproducible check, rather than as a reproduction of the original QMSum evaluation.

The same pinned DeepSeek V4.1 Flash SKU read each packet and assessed the summarized responses using the QMSum question, the reference summary and randomly ordered answer labels. The judge saw neither retrieval labels nor transcript excerpts. Its rubric is a bounded comparative measure, with possible same-model preference and sensitivity to the reference and rubric. All 70 judge requests returned valid grades for the available candidates. Five native and two turn reader calls returned incomplete responses and were left missing in paired analysis. The missing-as-zero sensitivity penalizes the arm with more incomplete responses. [Blinded rubric and reader freeze](live-freeze.json) · [Rubric scores and missing reasons](live-scores.json) · [Paired summary](live-summary.json) · [Local ROUGE-L](rouge-l.json)

The 210 no-collection reader calls settled for $0.028226 and the 70 blinded judge calls for $0.004447, a combined $0.032673 under the authorized $1 limit. Every provider receipt settled. Outbound data was limited to the frozen public questions, retrieved packets of up to 4,096 UTF-8 bytes per answer, generated answers, and reference summaries in the judge stage. [Separate reader and judge receipts](live-usage.json)
