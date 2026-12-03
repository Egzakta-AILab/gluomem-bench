# Semantic retrieval through the product SDK

This replay invokes `EmbeddedMemoryClient.recall_semantic_transcript` against two locally rebuilt source-first stores. The SDK rechecks source admission and visibility on every call. The 2 KiB arm uses 0.90 dense and 0.10 lexical weight. The 4 KiB arm uses 0.65 and 0.35. Both add a 0.40 adjacent boost inside each verified chronological segment and date. The weights were frozen before this replay. The product implementation uses bounded source units and date boundaries, so some packets differ from the earlier offline bridge's original session boundaries and lexical tokenizer. [Design](design.json) · [Packet and source proof](packet-freeze.json)

The conv-44 store rebuilt the 54 original admitted pages. The conv-47 store rebuilt 52 explicitly admitted alternate pages from 31 pinned public event receipts, including seven whose original payload envelopes had been scrubbed. Both scopes matched persisted source receipts and all served excerpts were within the approved active source projection. Local probes omitted unadmitted and foreign-scope sources and withheld a source withdrawn after the cache had warmed. The final SDK snapshot added a unit bound above both projections, and all 396 packets reproduced byte-for-byte from the initial snapshot. [Source proof](packet-freeze.json) · [Snapshot parity](sdk-replay-audit.json)

| Local measurement | conv-44 | conv-47 |
|---|---:|---:|
| Rebuild and verify source-first store | 0.73 s | 0.93 s |
| Build cold projection and answer first local query | 1.52 s | 1.46 s |
| Warm 2 KiB semantic lookup p95 | 68.0 ms | 74.5 ms |
| Warm 4 KiB semantic lookup p95 | 68.5 ms | 73.9 ms |
| Warm 4 KiB native character lookup p95 | 32.6 ms | 33.3 ms |
| Warm 4 KiB compact SDK lookup p95 | 40.0 ms | 40.7 ms |

The cold local model load was 8.73 s. The warm SDK timings include batch-one query encoding, verified source reads, scoring and packing. The two histories each built one projection and had 96 and 300 warm document-cache hits respectively. Control timings use the rebuilt source and match the exact archived product packet hashes. [Local timing](local-cost.json) · [Per-query control timings](control-latencies.json)

## Matched hosted outcomes

| Reader evidence | conv-44 /48 | Reader tokens | Reader USD | Reader p95 | conv-47 /150 | Reader tokens | Reader USD | Reader p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Product semantic, 2 KiB | 22 | 33,699 | $0.003914 | 2.45 s | 104 | 106,330 | $0.012157 | 1.33 s |
| Product semantic, 4 KiB | **29** | 60,384 | $0.006780 | 1.44 s | 110 | 189,805 | $0.019395 | 1.64 s |
| Native SDK character, 4 KiB | 24 | 63,035 | $0.007090 | 2.06 s | 95 | 195,064 | $0.022074 | 1.97 s |
| Compact SDK native, 4 KiB | 21 | 72,456 | $0.006727 | 1.42 s | 69 | 209,217 | $0.023947 | 1.64 s |
| Mem0 native packet | **29** | **22,885** | **$0.002752** | 1.67 s | **115** | **90,341** | **$0.010612** | 1.61 s |

At 4 KiB the SDK retained the offline hybrid's gain over native character retrieval. On conv-44 it gained nine cases and lost four, a +10.4 pp difference with a conditional 95% question-bootstrap interval of −4.2 to +25.0 pp. On conv-47 it gained 23 and lost eight, a +10.0 pp difference with an interval of +3.3 to +17.3 pp. Reader token use fell 4.2% and 2.7%. The product tied Mem0 on conv-44 and trailed it on conv-47, with more than twice the reader tokens on both. [Results and paired comparisons](results.json)

At 2 KiB the product gained two answers against the same-budget native character control on conv-44, with 4.3% fewer reader tokens. Against 4 KiB native character on conv-47 it gained nine and used 45.5% fewer tokens, with a conditional interval of −2.0 to +14.0 pp. At 2 KiB temporal accuracy fell from 5/11 to 2/11 on conv-44 and from 20/34 to 16/34 on conv-47 against 4 KiB character. The 2 KiB semantic arm made up the difference on conv-47 single-hop requests, which improved from 61/83 to 73/83. [Category scores](results.json)

All 396 product outcomes were scored. The replay used 306 earlier outcomes after proving identical full reader inputs and settled receipts. The other 90 packets used 90 reader and 90 judge calls, settling **$0.010222** with zero pending. These are two previously evaluated histories, with uncertainty estimated over questions within each history. [Exact dispatch](dispatch.json) · [Per-case time, token and provider cost](scores.json) · [New usage](usage.json)
