# Support-turn transfer beyond the two LoCoMo product histories

Frozen 4 KiB EmbeddingGemma2 hybrid improved exact annotated support-turn recall over character density in all eight additional histories. At 2 KiB its recall was close to the lexical-only ablation, and temporal questions favored the lexical baselines.

The eight histories contain **4,518 source turns** and **1,267 official questions exposed by the pinned LoCoMo adapter**. The scored set includes **1,255 questions** with all annotated support IDs uniquely resolvable and **1,926 distinct question–support-turn targets**. Four questions lacked a support annotation and eight had at least one unresolvable annotation. The two previously used product histories, conv-44 and conv-47, are excluded. Other research campaigns may have encountered some of these eight histories. The run preserved the original dated speaker-tagged formatting, Gemma weights, 0.40 same-session adjacent spread and whole-turn packing. BM25 uses the same packing and adjacent spread with dense weight set to zero. The character control uses the prior character-density ranking with the same byte cap.

| Evidence | Byte cap | Exact support recall | Any support | All support | Supporting turns found |
| --- | ---: | ---: | ---: | ---: | ---: |
| Character density | 2 KiB | 57.19% | 64.22% | 51.87% | 894 / 1,926 |
| Whole-turn BM25 | 2 KiB | 64.06% | 70.44% | 58.65% | 988 / 1,926 |
| Frozen Gemma hybrid | 2 KiB | 64.33% | 71.79% | 58.41% | 1,024 / 1,926 |
| Character density | 4 KiB | 65.74% | 73.39% | 59.36% | 1,068 / 1,926 |
| Whole-turn BM25 | 4 KiB | 71.73% | 78.41% | 65.66% | 1,162 / 1,926 |
| Frozen Gemma hybrid | 4 KiB | 74.70% | 81.67% | 68.29% | 1,218 / 1,926 |

The absolute recall averages fraction of gold support turns retrieved per question. For the paired comparison, each history gets equal weight. The 95% intervals resample the eight paired histories and describe uncertainty conditional on this panel.

| Gemma minus control | Cap | Recall difference, pp | Any-support difference, pp | All-support difference, pp |
| --- | ---: | ---: | ---: | ---: |
| Character density | 2 KiB | +6.38 [2.72, 9.90] | +6.89 [3.58, 10.11] | +5.58 [1.16, 9.81] |
| BM25 | 2 KiB | +0.03 [−2.11, 1.98] | +1.26 [−0.66, 3.05] | −0.66 [−3.17, 1.69] |
| Character density | 4 KiB | +8.79 [6.49, 11.17] | +8.23 [5.52, 10.79] | +8.64 [6.21, 11.16] |
| BM25 | 4 KiB | +3.05 [1.57, 4.40] | +3.35 [1.53, 5.04] | +2.64 [1.32, 3.90] |

The 2 KiB Gemma policy improved recall over character density in seven histories and lost 1.50 points on conv-30. Its temporal recall was 9.92 points below character density and 13.06 below BM25. At 4 KiB, Gemma was 0.97 points above character density on temporal recall and 2.10 points below BM25. The largest 4 KiB gain over character density was on single-hop questions at +12.35 points. Separate per-history and per-task results include all three coverage measures and the native annotation denominators.

The experiment scored source-turn retrieval only. It made zero hosted model requests and incurred zero provider cost. Support-turn recall is a retrieval diagnostic.

[Per-history and task results](result.json) · [Hashed case-level support diagnostics](case-results.json) · [Frozen protocol](protocol.json)
