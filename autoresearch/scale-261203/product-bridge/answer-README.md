# SDK passage bridge answer confirmation

The opt-in SDK native-plus-character path answered **24 of 48** conv-44 questions correctly, compared with **12** for native GluoMem, **26** for each offline research policy, **29** for Mem0 and **17** for Cognee. All arms use the same frozen conv-47 reader and semantic judge. The SDK gain over native GluoMem was 25.00 percentage points (paired 95% question-resampling interval +8.33 to +41.67 points). The SDK trailed the research fusion by 4.17 points (−10.42 to 0.00) and Mem0 by 10.42 points (−25.00 to +4.17). The interval applies to the fixed conv-44 history and roster.

| Evidence | Correct / 48 | Multi-hop / 17 | Open-ended / 4 | Single-hop / 16 | Temporal / 11 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mem0 native | 29 | 10 | 0 | 13 | 6 |
| Offline research fusion | 26 | 7 | 0 | 14 | 5 |
| Offline character density | 26 | 5 | 0 | 15 | 6 |
| SDK native plus character | 24 | 5 | 0 | 14 | 5 |
| Cognee native | 17 | 7 | 0 | 5 | 5 |
| GluoMem native | 12 | 3 | 0 | 6 | 3 |

The SDK replay verified all 54 admitted pages against the original source corpus, proved coverage of exactly 54 stored source rows in the expected scope, and checked every served line against the admitted source. All 144 packets were within 4 KiB. Across the 48 questions, native packets matched their frozen comparator in 48 cases, SDK source-character packets matched fixed character density in 14, and SDK native-plus-character packets matched research fusion in 17. The product-fusion packets had mean line Jaccard overlap of 0.925 with research fusion, and 11 of 48 included both native evidence and character passages. The answer confirmation covers the SDK native-plus-character condition.

Seventeen exact same-question reader envelopes reused their prior settled reader and judge outcomes. The other 31 readers and 31 graders settled under the same pinned no-collection model and rubric. Every newly metered reader matched its frozen envelope, and all 48 answers produced usable grades. Actual new spend was **$0.005614**, comprising $0.005219 for 40,677 reader tokens and $0.000395 for judging. Across all 48, including verified reuse, the receipt-accounted reader uses 63,035 tokens and the overall reader-plus-judge cost is $0.007708. SDK lookup p95 rose from 9.62 ms on native retrieval to 46.39 ms on the opt-in path. The effective reader p95 across new and reused receipts was 2.06 s. That figure combines dispatches from the two runs.

[Answer outcomes and paired comparisons](answer-result.json) · [Frozen answer plan](answer-freeze.json) · [SDK packet integrity and latency](result.json) · [Matched offline comparison](../bridge/README.md)
