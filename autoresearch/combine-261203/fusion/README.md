# Combining turn and character retrieval

This experiment fuses local BM25 transcript-turn ranks and character n-gram density ranks over the same eligible source. Each ranker proposes up to 64 candidates. Shared source spans receive both reciprocal-rank votes. The packer keeps the highest-scoring complete spans that fit, skipping overlapping spans and identical text, then restores source order. Packets contain up to 4,096 UTF-8 bytes.

The discovery screen compared three relative turn weights and two RRF offsets by mean recall of unique annotated support phrases, giving the measurable public families equal weight. Three candidates advanced to validation. The frozen winner used equal weights and offset 60. Its validation recall was 62.57%, versus 51.09% for turns and 62.74% for character with density packing. [Selection](selection.json)

## Confirmation evidence

Eligible turn annotations yielded 318 measurable confirmation cases across three families. The audit uses unique source-local n-grams, which show evidence coverage but do not directly measure answerability.

| Family | Measurable cases | Fusion phrase recall | Turn phrase recall | Character phrase recall | Fusion / turn / character covered every eligible turn |
|---|---:|---:|---:|---:|---:|
| LoCoMo | 112 | 61.05% | 60.26% | 59.24% | 60 / 57 / 58 |
| BEAM 128K | 100 | 51.96% | 36.39% | 58.15% | 44 / 27 / 51 |
| LongMemEval-S | 106 | 82.24% | 79.83% | 90.32% | 85 / 83 / 93 |

The confirmation kept the research corpus and its externally supplied source scope. This kit does not change the embedded SDK or establish that histories above its source-byte limit can be served through that SDK. MemoryAgentBench enters the answer arm but had no usable turn annotations for this evidence audit. [Confirmation evidence](confirmation-support.json)

## Matched answer outcomes

Keep the existing fixed controls. Fusion increased BEAM utility over turns and gained four exact everyday answers, but it scored below fixed character retrieval in all four public families. The 148 matched requests comprise 16 task- and history-balanced questions selected by the existing picker per approved public family and all 84 independent fictional everyday questions across 12 histories. All arms use the short reader, pinned DeepSeek Flash through OpenRouter with data collection denied, and native task grading. The fixed controls use archived outcomes. The paired uncertainty intervals do not account for repeat-serving drift or generalization beyond the selected cases.

| Arm | LoCoMo | LongMemEval-S | BEAM 128K | MemoryAgentBench | Everyday | Equal-family macro | 80% macro + 20% weakest | Reader tokens | Reader USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fusion | 54.17% | 71.43% | 62.51% | 35.71% | 88.59% | 62.48% | 57.13% | 98,894 | $0.014535 |
| Fixed turns | 50.00% | 80.95% | 52.68% | 42.86% | 85.78% | 62.45% | 58.53% | 92,286 | $0.012919 |
| Fixed character density | 62.50% | 80.95% | 67.76% | 39.29% | 87.67% | 67.63% | 61.96% | 99,691 | $0.014942 |

Missing grades count as zero. The paired comparison was 13 wins, 126 ties and 9 losses against turns and 8 wins, 130 ties and 10 losses against character. Fusion's macro difference was +0.03 percentage points versus turns (95% history-weighted interval −2.76 to +2.96) and −5.15 points versus character (−7.25 to −2.87). The weakest-family-weighted difference was −1.41 points against turns (−3.64 to +0.98) and −4.83 points against character (−6.51 to −3.01). On complete pairs the latter differences were −3.01 and −5.03 points. MemoryAgentBench represents four histories and LoCoMo two, which limits inference for the public subset. Public-only macro was 55.96% for fusion, 56.62% for turns and 62.62% for character. [Combined results](answer-results.json) · [Public subset results](public-answer-results.json)

Everyday exact success was 73 of 84 for fusion, 69 for turns and 72 for character. All three filled 18 of 19 appropriate unknowns, made one unsupported fill and returned zero stale or withdrawn values. Fusion and character had zero false abstentions, while turns had three. The synthetic chronology and gold are the previously frozen independent panel. [Corpus and gold manifest](../../transfer-261203/fresh/manifest.json)

Fusion's completed records bind all 148 answer request digests to metering receipts. Twenty-three identical everyday payloads reused their previously scored turn responses. The other 125 reader calls and 91 judge calls settled at $0.020752 for 144,368 tokens, with zero outstanding holds. The first public batch encountered five pre-dispatch reservation denials from full-context reserves. It resumed with three workers, preserved the completed grades and made no duplicate paid retries. The two dispatches used the same combined $1 ceiling. [Frozen public plan](public-plan.json) · [Frozen combined plan](plan.json)
