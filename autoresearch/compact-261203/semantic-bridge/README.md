# EmbeddingGemma2 transfer on the fixed LoCoMo histories

The 2 KiB arm froze the previously selected 0.90 EmbeddingGemma2 and 0.10 lexical weights. The 4 KiB arm froze 0.65 and 0.35. Both add a 0.40 boost from adjacent turns within the same source session, and pack whole dated, speaker-tagged turns in transcript order. Sparse scores are max-normalized BM25 and dense scores are nonnegative cosine similarities. Full-turn boundaries and same-session pooling of adjacent scores distinguish this transfer implementation from the earlier 768-byte chunk search. Neither weights nor thresholds were fit on these histories. [Design freeze](design.json) · [Eligible packet plan](dispatch.json)

The two histories contain 675 and 689 admitted source turns and share 48 and 150 questions with the archived reader comparison. The conv-44 source matches 54 original admitted pages. The conv-47 proof matches all 31 original event receipts and opens the pinned public turns as an alternate local reconstruction under explicit admission. Seven original payload envelopes had been scrubbed. The alternate includes 205 turns from those sessions, verified against their original receipt hashes and local product admission proof. These results apply to that alternative admitted source and the two fixed histories. [Source reconstruction](reconstruction.json)

Embedding ran locally on the RTX 4080 SUPER in BF16 with the original document/query prompts and attention-masked mean pooling. Document encoding took 1.66 s and 1.41 s for each history. Batched GPU query encoding averaged 1.80 and 2.33 ms per query, and separate CPU scoring and packing p95 stayed below 0.66 ms. The common hosted reader and judge used the original 512/256 completion caps and pinned DeepSeek V4.1 Flash with data collection denied. [Local measurements](local-cost.json)

## Matched answer results

| Reader evidence | conv-44 correct /48 | Reader tokens | Reader USD | p95 | conv-47 correct /150 | Reader tokens | Reader USD | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EmbeddingGemma2 hybrid, 2 KiB | 21 | 33,775 | $0.004019 | 1.40 s | 104 | 106,358 | $0.012218 | 1.22 s |
| EmbeddingGemma2 hybrid, 4 KiB | **30** | 60,396 | $0.006987 | 1.40 s | 110 | 189,856 | $0.019265 | 1.57 s |
| Native SDK character, 2 KiB | 20 | 35,207 | $0.004603 | 1.63 s | — | — | — | — |
| Native SDK character, 4 KiB | 24 | 63,035 | $0.007090 | 2.06 s | 95 | 195,064 | $0.022074 | 1.97 s |
| Compact SDK native, 4 KiB | 21 | 72,456 | $0.006727 | 1.42 s | 69 | 209,217 | $0.023947 | 1.64 s |
| Mem0 native packet | 29 | **22,885** | **$0.002752** | 1.67 s | **115** | **90,341** | **$0.010612** | 1.61 s |

The 4 KiB hybrid gained 10 cases and lost four against 4 KiB native SDK character retrieval on conv-44, a +12.5 pp point difference with a conditional 95% question-bootstrap interval of −2.1 to +27.1 pp. On conv-47 it gained 23 and lost eight, a +10.0 pp difference with an interval of +3.3 to +17.3 pp. Reader tokens fell 4.2% and 2.7%. This supports further comparison as a local retrieval variant on similar histories. Against Mem0 it gained one net case on conv-44 and lost five on conv-47, with more than twice the reader tokens on both. [Pairwise results](results.json)

The 2 KiB hybrid used 45.5% fewer reader tokens than the native 4 KiB SDK on conv-47 and gained nine net answers. It gained 12 answers on single-hop questions and lost four on temporal questions. On conv-44 the 2 KiB hybrid beat its exact-budget SDK comparator by one and used 4.1% fewer tokens. Against the 4 KiB SDK it lost three net answers, including a temporal drop from 5/11 to 1/11. The 4 KiB hybrid recovered temporal performance to 7/11 and increased conv-47 single-hop accuracy from 61/83 to 75/83. Conv-47 packets used at least one turn from an explicitly reconstructed session on 113/150 requests at 2 KiB and 149/150 at 4 KiB. [Case scores](scores.json)

All 396 new reader requests and their 396 judge calls settled, with no ungraded outcomes. The reader audit matched all frozen payload hashes. Total new usage was **$0.046433** with zero pending holds. The SDK and Mem0 control rows reuse their original settled common-reader receipts. [Receipt audit and comparison](results.json) · [New usage](usage.json)
