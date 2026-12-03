# Offline LFM write-time cards

The pinned local LFM2.5-8B-A1B Q8 model processed 1,364 source turns before opening benchmark questions. The index keeps exact, 5–18-word extracts suggested by the model, with original speaker and observed session date taken from the source. The reader packet combines selected extracts with whole original turns. A card must still point to an eligible turn and its quote must be present verbatim. Both histories use the same frozen policy, only approved LoCoMo questions, and the original pinned no-collection DeepSeek reader and semantic judge. The conv-47 prototype uses the pinned public history as a source-preserving alternative.

## Initial local writing and matched answers

| History | Write batches | Invalid or truncated | Qualified / parseable proposals | Unsupported quotes rejected | Model input / output tokens | Local write time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| conv-44 | 50 | 23 | 89 / 162 | 6 | 37,761 / 16,694 | 83.79 s |
| conv-47 | 57 | 34 | 52 / 93 | 7 | 37,319 / 17,532 | 133.23 s |

All 141 qualified quotes matched their original turn text. The 57 invalid/truncated outputs supplied no first-phase cards; 55 reached the generation limit. Other parseable proposals were filtered for length or structure. The checks establish literal source support, and the original speaker statements remain observations from the corpus. The writer spent zero provider dollars.

| History | Write-time cards | Same-budget original passages | Prior 4 KiB SDK | Mem0 |
| --- | ---: | ---: | ---: | ---: |
| conv-44 | 20/48 | 26/48 | 24/48 | 29/48 |
| conv-47 | 72/150 | 87/150 | 95/150 | 115/150 |

Against token-matched raw passages, cards lost 12.50 points on conv-44 (paired history-conditional 95% interval −22.92 to −4.17) and 10.00 points on conv-47 (−15.33 to −4.67). Conv-44 card scores by type were 3/17 multi-hop, 0/4 open-ended, 12/16 single-hop and 5/11 temporal, versus 5, 1, 13 and 7 for passages. Conv-47 card scores were 3/20, 5/13, 51/83 and 13/34, versus 7, 7, 57 and 16. The raw and card arms shared a 768-token exact-verified LFM evidence ceiling and 4 KiB byte cap. DeepSeek reader totals differed by 173 tokens on conv-44 and 246 on conv-47.

Card reader-plus-judge cost and per-stage latency are in the result JSON. Card reader p95 was 1.381 s on conv-44 and 1.772 s on conv-47, versus 1.671 s and 1.676 s for passages. Local pack p95 was approximately 16.5 ms including exact tokenizer verification after batch rank precomputation. It represents a different serving path from the full SDK lookup. All 396 reader envelopes matched the freeze, all outputs had usable native grades, and new provider spend was **$0.043613**.

At an illustrative constant 225 W and $0.15/kWh, the initial local write electricity cost is $0.000786 for conv-44 and $0.001249 for conv-47, excluding hardware, model startup and indexing. Relative to same-budget raw passages, conv-44 cards had higher reader fees and conv-47 cards would take about 572 reads to offset that assumed electricity cost. Against the larger prior SDK packets, the lower reader fees imply approximately 22 and 25 reads respectively, alongside lower answer accuracy. These are conditional cost calculations.

[First-phase protocol](protocol.md) · [Write audit](write-summary.json) · [Initial matched answers and receipt audit](answer-result.json)

## Repaired write pass

The repair revisited exactly the 57 failed parents and their 949 source turns, split into 166 batches of at most six turns. No questions, labels or answer outcomes entered the write run. The exact original qualification and source-eligibility checks still apply. Three outputs were only partially parseable. The parser could admit only complete typed card objects from those outputs and always rechecked the literal quote. The remaining 163 batches produced complete JSON. All original cards remained available.

| History | Retried source turns | Unique supporting turns, first → repaired | New unsupported quotes rejected | Retry input / output tokens | Retry write time |
| --- | ---: | ---: | ---: | ---: | ---: |
| conv-44 | 394 | 89 → 160 | 5 | 25,223 / 10,585 | 54.73 s |
| conv-47 | 555 | 52 → 132 | 3 | 32,916 / 15,199 | 74.15 s |

| History | Repaired cards | Initial cards | Same-budget original passages | Prior 4 KiB SDK | Repaired reader tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| conv-44 | 21/48 | 20/48 | 26/48 | 24/48 | 43,649 |
| conv-47 | 79/150 | 72/150 | 87/150 | 95/150 | 137,584 |

The repair improved against first cards by 2.08 points on conv-44 (paired conditional 95% interval −4.17 to +10.42) and 4.70 on 149 complete conv-47 pairs (0 to +9.40). It remained behind same-budget passages on conv-44 by 10.42 points (−22.92 to +2.08) and on complete conv-47 pairs by 5.37 points (−10.07 to −1.34). Repair categories were 3/17 multi-hop, 0/4 open-ended, 13/16 single-hop and 5/11 temporal on conv-44, and 5/20, 6/13, 54/83 and 14/34 on conv-47. One repaired conv-47 grade was unavailable.

Repair reader fees were $0.005178 and $0.014716, both slightly above same-budget passages. Under the earlier illustrative tariff assumptions, the combined initial-and-repair electricity cost is roughly $0.00130 and $0.00194 per history. There is no reader-fee payback against same-budget raw passages. Against prior SDK packets, the same assumptions yield 33 and 40 reads to break even on electricity while accuracy remains lower. Repair read provider p95 was 1.44 s and 1.38 s. All 198 newly metered repair readers matched the frozen envelopes. The repair spent $0.022016, bringing combined new provider spend to **$0.065629** with no outstanding charges.

[Repair write audit](repair/write-summary.json) · [Matched repair outcomes and paired uncertainty](repair/answer-result.json) · [Local model provenance](model-provenance.json)
