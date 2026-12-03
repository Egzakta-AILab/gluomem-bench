# Do the compact LoCoMo packets need an encoder?

This follow-up repeats the 48 conv-44 and 150 conv-47 questions with a lexical-only evidence ranking. The ablation removes the dense term from the product semantic policy. It keeps max-normalized word BM25, a 0.40 adjacent boost within each verified date segment, stable ranking, and source-order rendering of whole units at 2 and 4 KiB. The same pinned DeepSeek reader and strict judge used the original 512/256 token caps with data collection denied. Settings were frozen before this study's answers were scored. The histories and earlier comparator results were already known. [Design](design.json) · [Dispatch](dispatch.json)

The eight-history evidence-only transfer used raw turns and original session IDs. This answer ablation uses the product SDK's exact verified units and contiguous-date boundaries. It shares source eligibility and rendering with the product Gemma arms. Candidate ranking uses no encoder or vector index. The test store uses deterministic fixture vectors if needed to satisfy the writer's storage interface, and no trained embedding model loads. The product experiment reproduces the 54 admitted conv-44 pages and 52 explicitly admitted conv-47 alternate pages. [Verified source receipts](packet-freeze.json)

| Verified local lookup p95 | conv-44 | conv-47 |
|---|---:|---:|
| Lexical with adjacency, 2 KiB | 6.22 ms | 6.13 ms |
| Lexical with adjacency, 4 KiB | 6.23 ms | 6.11 ms |
| Product Gemma hybrid, 2 KiB | 67.97 ms | 74.47 ms |
| Product Gemma hybrid, 4 KiB | 68.51 ms | 73.92 ms |
| Native SDK character, 4 KiB | 32.57 ms | 33.25 ms |

Local timing includes source verification, scoring and packing. The Gemma SDK timing also includes interactive query encoding. The lexical source rebuild took 226 and 211 ms. Its first verified lookups took 6.41 and 6.16 ms. [Lexical timing](local-cost.json) · [Earlier product timing](../semantic-product/local-cost.json)

## Matched answers

| Reader evidence | conv-44 /48 | Reader tokens | Reader USD | Reader p95 | conv-47 /150 | Reader tokens | Reader USD | Reader p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lexical with adjacency, 2 KiB | 22 | 33,529 | $0.004028 | 1.48 s | 99 | 103,992 | $0.012078 | 1.35 s |
| Lexical with adjacency, 4 KiB | 28 | 60,296 | $0.007033 | 1.32 s | 106 | 187,961 | $0.020543 | 1.65 s |
| Offline Gemma bridge, 2 KiB | 21 | 33,775 | $0.004019 | 1.40 s | 104 | 106,358 | $0.012218 | 1.22 s |
| Offline Gemma bridge, 4 KiB | **30** | 60,396 | $0.006987 | 1.40 s | **110** | 189,856 | $0.019265 | 1.57 s |
| Product Gemma hybrid, 2 KiB | 22 | 33,699 | $0.003914 | 2.45 s | 104 | 106,330 | $0.012157 | 1.33 s |
| Product Gemma hybrid, 4 KiB | 29 | 60,384 | $0.006780 | 1.44 s | **110** | 189,805 | $0.019395 | 1.64 s |
| Native SDK character, 2 KiB | 20 | 35,207 | $0.004603 | 1.63 s | — | — | — | — |
| Native SDK character, 4 KiB | 24 | 63,035 | $0.007090 | 2.06 s | 95 | 195,064 | $0.022074 | 1.97 s |

At 2 KiB, lexical and product Gemma tied on conv-44 with six wins and six losses. Lexical trailed by five on conv-47, a −3.33 pp difference with a conditional question-bootstrap interval of −10.0 to +3.33 pp. At 4 KiB lexical trailed product Gemma by one and four answers. Against 4 KiB character, lexical gained four and 11 answers. The conv-47 difference was +7.33 pp, with an interval from +0.67 to +14.0 pp. [Paired outcomes](results.json)

At 2 KiB lexical answered **5/11** and **18/34** temporal questions, versus **2/11** and **16/34** for product Gemma. At 4 KiB it reached **6/11** and **22/34**, versus **7/11** and **19/34** for Gemma. The CPU policy is a viable low-latency alternative on these histories, with a measured loss of five conv-47 answers at 2 KiB against Gemma and an approximately 11–12× lower local p95. Tests on new histories would establish how often that trade-off holds. [Per-case answers and receipts](scores.json)

All 396 arm rows were graded. There were 394 new reader requests and 394 judge calls, one exact archived reuse and one exact in-run duplicate. All new reader hashes matched settled receipts. The runs cost **$0.047319**, with no outstanding holds. All 188 optimization tests passed. [Provider usage](usage.json)

## Public SDK parity

The opt-in `EmbeddedMemoryClient.recall_transcript(..., join_pages=True, rank_adjacent=True)` reproduced **396/396** paid packets byte-for-byte under the same active-source receipts. Its verified warm p95 at 2 and 4 KiB was **6.11 and 6.27 ms** on conv-44 and **6.18 and 6.29 ms** on conv-47. Cold first reads took 6.24 and 6.05 ms. The parity replay made zero provider calls. The receipt binds the archived dispatch and the callable SDK source hashes, so its answer scores carry over from the packets above. [Public SDK receipt](sdk-parity.json) · [Per-query SDK timing](sdk-parity-rows.json)
