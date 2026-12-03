# GluoMem memory systems benchmark

December 3, 2026

GluoMem’s source-first write path kept hosted ingestion costs at zero in the matched public pilot. Its new opt-in semantic SDK improved answers on both measured LoCoMo histories compared with the previous whole-turn SDK. Mem0 matched or exceeded its accuracy while sending fewer reader tokens. The strongest release case is to keep both the CPU and semantic paths opt-in and use the benchmark to test which evidence to send under a fixed token budget. [Full semantic study](SEMANTIC_MEMORY_ITERATION.md) · [GluoMem SDK and lifecycle documentation](https://github.com/Egzakta-AILab/GluoMem/blob/main/docs/semantic-transcript.md)

## Product and competitor results

The same pinned DeepSeek V4.1 Flash reader and blinded LoCoMo semantic judge handled archived native GluoMem, Mem0, Cognee and source-first SDK evidence. Readers received up to 4 KiB of evidence. Token totals include reader input and output and exclude writes and grading.

| Evidence | conv-44 correct / 48 | Reader tokens | conv-47 correct / 150 | Reader tokens |
| --- | ---: | ---: | ---: | ---: |
| Earlier GluoMem claim recall | 12 | 39,444 | 60 | 62,862 |
| Previous GluoMem whole-turn SDK | 24 | 63,035 | 95 | 195,064 |
| New GluoMem CPU BM25 + adjacent turns | 28 | 60,296 | 106 | 187,961 |
| New GluoMem semantic SDK | **29** | 60,384 | 110 | 189,805 |
| Mem0 native | **29** | **22,885** | **115** | **90,341** |
| Cognee native | 17 | 58,522 | 79 | 167,670 |

The semantic SDK gained 10.4 percentage points on conv-44 (paired 95% interval −4.2 to +25.0) and 10.0 on conv-47 (+3.3 to +17.3) over the previous whole-turn SDK. At 4 KiB, its warm local lookup p95 was 69–74 ms, compared with about 6 ms for the new CPU path. Reader fees were $0.006780 and $0.019395, compared with Mem0’s $0.002752 and $0.010612. Loading the local semantic model took 8.73 s on the benchmark GPU, and first projection plus lookup took about 1.5 s per history. These are two repeatedly measured histories. [SDK accuracy, cost and timings](../../autoresearch/compact-261203/semantic-product/README.md) · [CPU parity and timings](../../autoresearch/compact-261203/lexical-adjacent/README.md)

## Writes, lifecycle and actions

On the matched 297-page public pilot, source-first GluoMem admitted every page locally for $0 in hosted write fees, versus $0.125 for Mem0 and $0.333 for Cognee. Mem0 had the cheapest reader. The older GluoMem claim writer consumed 594 hosted calls and $0.128 on conv-47, where seven event envelopes were later scrubbed. The newer conv-47 comparison verifies the receipt hashes and rebuilds the pinned public source into an alternate source-preserving store. The embedded SDK checks explicit source admission, access scope and visibility even when cached, including withdrawal after cache warmup. [Native public costs and scope](UNIFIED_MEMORY_COMPARISON.md) · [Original lifecycle trace](EVERYDAY_MEMORY_RESEARCH.md) · [SDK lifecycle probes](../../autoresearch/compact-261203/semantic-product/README.md)

On 299 held synthetic actions, a one-call verifier improved exact completion from 217 to 238 versus the earlier history gate and reduced unsupported fills from 41 to 28. It exposed older evidence on 112 of 240 nonhistorical requests. Putting the gate first removed that exposure and completed 228 actions, with the same 28 unsupported fills. Keep field-level subject, time, abstention and withdrawal checks in the acceptance criteria for actions. [Tool-action and field audit](LARGE_MEMORY_CAMPAIGN.md)

## Generalization and efficiency

The frozen 4 KiB semantic hybrid retrieved 74.70% of annotated support per question across the other eight LoCoMo histories (1,255 questions), versus 65.74% for character density and 71.73% for whole-turn BM25. The equal-history gain over character density was 8.79 points (95% interval +6.49 to +11.17). At 2 KiB Gemma and BM25 were nearly tied overall, and BM25 led on temporal evidence. This was an offline retrieval check. The native-answer tests measure a separate outcome. [Eight-history evidence audit](../../autoresearch/compact-261203/history-transfer/README.md)

Across 594 measured answers in LoCoMo, LongMemEval, BEAM, MemoryAgentBench, PersonaMem and QMSum, always sending 2 KiB saved 39.58% of reader tokens and lost 7.09 points of equal-family quality. The gated learned policy saved 4.84% and lost 0.06 points while its weakest family fell 4.55 points, beyond the four-point family limit. The 39 additional meeting questions offer a targeted efficiency result. The 2 KiB policy saved 42% of reader tokens and scored 2.13/4 versus 2.20 for 4 KiB MiniLM, with a paired interval spanning zero. [Six-family actual-answer study](SEMANTIC_MEMORY_ITERATION.md#a-single-optimization-loop-across-six-families) · [Fresh meeting results](../../autoresearch/compact-261203/encoder/fresh/results.json)

## Release and next test

The published SDK exposes CPU retrieval through `recall_transcript(..., rank_adjacent=True)` and semantic retrieval through `recall_semantic_transcript`. A release check also caught a change to native keyword search. The compatibility fix restores its earlier behavior of trying a broader search only after an exact search returns no matches. Both new transcript paths rank their own verified passages independently. Historical native and native-assisted control scores in this report come from their archived requests and receipts. [SDK release](https://github.com/Egzakta-AILab/GluoMem/commit/4f210b825b80825454ff908bbfbe2328acae476c) · [Native search compatibility fix](https://github.com/Egzakta-AILab/GluoMem/commit/6685434046e0050c2c71c075b1b4ffb6b3b59256)

A post-fix offline replay reproduced all 396 graded packets from the new CPU transcript path. For the older native-assisted SDK control it reproduced 48/48 packets at both budgets on conv-44, and 150/150 at 2 KiB and 148/150 at 4 KiB on conv-47. Enabling `search.fts_or_fill_partial_results=true` reproduced all 150 frozen 4 KiB control packets on conv-47. These checks incurred zero hosted calls and preserve the original grades. [Release SDK revision](https://github.com/Egzakta-AILab/GluoMem/commit/51fb86058bfc970d240a4a2d198ea0ae1a3025e6) · [Final CPU packet replay](../../autoresearch/compact-261203/release/sdk-parity.json)

The next comparison should evaluate both opt-in paths on new whole histories and independently authored workflows. Compare the two SDK paths and Mem0 at matched actual reader-token budgets. The main candidate should select distinct supporting turns across people, dates and revisions, with whole verified turns available for fallback. Use exact answer or action success as the primary metric, and track temporal and multi-hop performance, unsupported or stale fields, false abstention, actual reader tokens, write costs and local plus hosted p95. Use eligible annotated-evidence replays to help distinguish missing support from reader or grading errors.

All hosted work used pinned routes and bounded evidence. The latest round reconciled 9,766 settled calls and **$0.683217** in fees, with zero outstanding from that round. The broader $50 campaign had **$25.594422** available after $9.392906 in settled fees, $13.012672 in earlier reservations and a $2 prior allowance. Local compute and electricity sit outside provider fees. Dates, exact rosters, scopes, and scoring units are preserved in the study reports. [Ledger reconciliation](../../autoresearch/compact-261203/accounting.json) · [Research archive](README.md)

## Publication checks

The benchmark release passed 1,105 portable tests and all 15 fixtures requiring an isolated test runtime. The portable run also recorded 68 skips and five slow-test exclusions. GluoMem's GitHub checks passed on Python 3.11, 3.12 and 3.13, including installation from built wheels and the live PostgreSQL contracts. [GluoMem release CI](https://github.com/Egzakta-AILab/GluoMem/actions/runs/47200733034)
