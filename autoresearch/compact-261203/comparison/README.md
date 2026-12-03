# Compact SDK head-to-head

Keep the existing whole-turn SDK packing. The highest-scoring compact policy, native-assisted sentence packing at 4 KiB, scored **21/48** versus **24/48** for the existing 4 KiB SDK on conv-44, then **69/150** versus **95/150** on conv-47. It used more reader tokens and more local lookup time on both histories. None of the compact policies cleared the prespecified quality/token gate against both the 4 KiB SDK and its same-budget control.

## Conv-44 selection

| SDK packet | Correct / 48 | Multi-hop / 17 | Open-ended / 4 | Single-hop / 16 | Temporal / 11 | Reader tokens | Reader + judge | SDK lookup p95 | Provider reader p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing native + character, 4 KiB | 24 | 5 | 0 | 14 | 5 | 63,035 | $0.007708 | 46.68 ms | 2.061 s |
| Existing native + character, 2 KiB | 20 | 4 | 0 | 11 | 5 | 35,207 | $0.005138 | 46.81 ms | 1.628 s |
| Compact character, 4 KiB | 20 | 6 | 0 | 11 | 3 | 72,561 | $0.008995 | 48.41 ms | 2.111 s |
| Compact native, 4 KiB | 21 | 5 | 0 | 12 | 4 | 72,456 | $0.007252 | 61.37 ms | 1.419 s |
| Compact native, 2 KiB | 19 | 5 | 0 | 12 | 2 | 37,677 | $0.004841 | 61.02 ms | 1.753 s |

The selected arm trailed existing 4 KiB SDK by 6.25 points (paired fixed-history 95% interval −18.75 to +6.25) while using 14.95% more reader tokens. Compact native at 2 KiB saved 40.23% of tokens versus existing 4 KiB SDK and dropped 10.42 points. Against the equal-budget 2 KiB SDK, it dropped 2.08 points and used 7.02% more tokens. The directly matched original controls scored Mem0 29, offline whole-turn character density 26, offline research fusion 26, Cognee 17, and native GluoMem 12.

## Conv-47 replication

This comparison rebuilds the same pinned public history into an isolated local source-first store. Both SDK arms use that same alternative store. Archived native controls reflect their earlier source-handling configurations, including the older GluoMem claim-writer, in which seven source-event envelopes were scrubbed. Both question rosters have previously measured outcomes and serve as fixed-history regression panels.

| Evidence | Correct / 150 | Multi-hop / 20 | Open-ended / 13 | Single-hop / 83 | Temporal / 34 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mem0 native, archived | 115 | 9 | 5 | 75 | 26 |
| Offline research fusion, archived | 103 | 8 | 8 | 66 | 21 |
| Existing SDK 4 KiB, source-first replay | 95 | 6 | 8 | 61 | 20 |
| Offline character density, archived | 94 | 6 | 8 | 60 | 20 |
| Cognee native, archived | 79 | 6 | 5 | 60 | 8 |
| Compact native, source-first replay | 69 | 5 | 3 | 51 | 10 |
| GluoMem native, archived | 60 | 4 | 2 | 49 | 5 |

The selected compact policy lost **17.33 points** versus the same-budget 4 KiB SDK (paired history-conditional bootstrap 95% interval **−26.00 to −8.67**, 10 wins, 104 ties and 36 losses). Temporal and single-hop questions each accounted for ten net lost correct answers. Reader tokens rose by 7.26%, from 195,064 to 209,217. Effective reader-plus-judge receipt cost rose from $0.023599 to $0.025531. SDK lookup p95 rose from 52.25 to 66.56 ms. Reader p95 was 1.97 s for the existing SDK and 1.64 s for compact. The existing SDK provider timing includes exact reused receipts from prior dispatches.

## Dispatch and verification

All SDK evidence passed its 2 KiB or 4 KiB cap and pinned source-integrity checks. The packet archive and offline provenance proof stayed byte-identical from selection through replication. The study reused 48 settled reader/judge pairs on conv-44 and 133 on conv-47. It dispatched 192 and 167 new pairs, respectively. All exact reader-body hashes reconciled against the ledger. There were zero ungraded answers, transport or driver failures, and outstanding reservations. New provider spend was **$0.054195** of the $1.50 ceiling.

[Protocol](protocol.md) · [Selection results](selection-result.json) · [Frozen nominee](selection-decision.json) · [Replication results](replication-result.json) · [Product packet and source receipts](../product/packet-freeze.json)
