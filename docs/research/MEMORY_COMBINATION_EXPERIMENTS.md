# Which memory components work together?

**The strongest tested combination for actions first decides whether the user is asking about the past, then lets the reader compare several eligible revisions.** It improved exact actions from 18/40 to 22/40 on a second, independently authored panel and preserved the previously correct answers. It also used about twice the active-only tokens and filled seven fields that should have stayed null. For ordinary public QA the fixed character retriever remains the strongest control. A separate SQLite index reproduced turn-packet contents exactly on all 532 cases and offers a path to larger stores.

We tested passage fusion, a learned retrieval router, temporal access to retained revisions, continuous meeting passages, and a disk-backed transcript index. Answer quality, inappropriate use of history, reader cost and local retrieval cost were measured separately. The hosted reader and judge used the pinned DeepSeek V4.1 Flash route with data collection denied. Freshness differs by experiment. The benchmark archives include reused questions and reader receipts. The temporal experiments include newly authored synthetic histories.

## Retrieval fusion and routing

**Combining two rankings inside one evidence packet.** We gave turn BM25 and character n-gram search up to 64 nominees each. Reciprocal-rank fusion rewarded text appearing in both. The packer handled overlaps and repeated text, preserved source order, and capped the result at 4 KiB. The policy was selected on development support annotations. For final answers the three arms used the same downstream task and reader on 16 questions from each of four public datasets and 84 everyday requests. The fixed controls reused prior answers. The five-family mean weights tasks and histories within each family before averaging the families.

| Retrieval policy on 148 requests | Five-family mean | Weakest-family-weighted score | Everyday exact /84 | Reader tokens | Reader USD |
|---|---:|---:|---:|---:|---:|
| Character retrieval with density packing | **67.63%** | **61.96%** | 72 | 99,691 | $0.014942 |
| Turn retrieval | 62.45% | 58.53% | 69 | **92,286** | **$0.012919** |
| Rank fusion | 62.48% | 57.13% | **73** | 98,894 | $0.014535 |

Fusion improved unique supporting-phrase recall on BEAM from 36.39% for turns to 51.96%. Character retrieval alone reached 58.15%. The five-family answer difference for fusion minus character was −5.15 percentage points, with a 95% history-weighted interval of −7.25 to −2.87. The evidence and answer results both support character retrieval for this comparison. [Fusion method, controls and receipts](../../autoresearch/combine-261203/fusion/README.md)

**Choosing one of the two packets per request.** GEPA, AdaEvolve and random search each evaluated 24 policies per seed over three seeds on discovery. A frozen exploratory router looked at how concentrated matching query terms were in the turn packet. No policy passed all validation safeguards. On 532 matched final requests its five-family mean was 65.86%, against 65.76% for character and 64.55% for turns. It saved 2.27% of reader tokens versus character but added one false abstention on everyday requests and required preparation of a second local packet on 239 requests. On 256 KiB samples its warm local p95 reached 40.80 ms, or 84.27 ms when rebuilding the turn index per request. This arm reused archived case-level grades and receipts after verifying packet hashes. [Search and family breakdown](../../autoresearch/combine-261203/routing/README.md)

## Combining intent detection with access to older records

Active-only lookup hid superseded values that users explicitly asked for. A two-stage policy first asked the model to distinguish historical from current intent and select a record handle, then expanded that record's verified lineage. A separate one-call policy put a bounded mixture of current and historical evidence from up to three eligible handles into the reader. We also tested two compositions. Both asked about intent first. The stricter composition required a verified prior on the selected handle. The broader one permitted the mixed packet whenever the router predicted historical intent and any eligible candidate had a prior. Other requests used the exact active reader input. Withdrawn records were ineligible throughout.

The first new panel had 64 actions across eight fictional timelines, including two revised subjects per timeline. The single-handle method was frozen before seeing the panel. The mixed packet and the two combinations were developed after its first routing results. Their scores here are exploratory. Each row includes its required router calls in the standalone spend. “Exposed” counts an earlier passage actually sent to the reader for a nonhistorical or withdrawn-target request. An exposed eligible passage can be unrelated to the target even if the final answer is correct.

| Policy | Exact /64 | Historical exact /24 | Other exact /40 | Other requests showing retained history /40 | Reader + router tokens | Attributed USD |
|---|---:|---:|---:|---:|---:|---:|
| Active only | 40 | 0 | 40 | 0 | 22,794 | $0.002994 |
| Router selects one lineage | 47 | 7 | 40 | 0 | 37,896 | $0.005028 |
| One reader, mixed current and eligible history | 57 | 17 | 40 | 40 | 31,124 | $0.003969 |
| Historical intent and selected handle has a prior, then mixed reader | 50 | 10 | 40 | 0 | 44,681 | $0.005813 |
| Historical intent and any eligible prior, then mixed reader | 57 | 17 | 40 | 8 | 46,608 | $0.006135 |

On the 56 previously authored temporal stress cases, the single-handle route gained six historical answers but lost three previously correct completed or surviving events. On the first new panel it supplied the target's earlier witness on 13/24 historical asks. The mixed packet supplied it on 24/24, but seven answers still failed. The broader intent check matched the one-reader outcomes while reducing unnecessary historical exposure on the 40 other requests from 40 to eight. All eight were withdrawn-target queries for which another record still had an eligible prior. Neither method exposed a withdrawn target in this panel. [First-panel trace and costs](../../autoresearch/combine-261203/temporal/README.md)

### Second prospective temporal comparison

We froze all five implementations and gate definitions before opening a separately authored panel of seven fictional histories, 40 actions and 63 argument values. The 23 multi-argument requests required every field to be correct to receive credit. These histories have variable event sequences, similar record names, corrections, withdrawals and explicit current instructions. Both gates reused exact active or mixed reader payloads as dictated by the router. The per-policy timings sum the applicable local lookup and observed API times. Each standalone cost includes its router if it used one.

| Frozen policy | Exact /40 | Historical exact /7 | Fields correct /63 | Unnecessary historical exposure /33 | Tokens | USD | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Active only | 18 | 0 | 31 | 0 | 12,322 | $0.001783 | 1.60 s |
| Router selects one lineage | 19 | 1 | 32 | 0 | 23,624 | $0.003494 | 2.41 s |
| One reader, mixed current and history | 20 | 4 | 33 | 19 | 14,798 | $0.002026 | 1.39 s |
| Historical intent and selected handle has a prior | 20 | 2 | 33 | 0 | 25,288 | $0.003690 | 2.41 s |
| Historical intent and any eligible prior | **22** | **4** | **36** | 1 | 25,821 | $0.003736 | 2.41 s |

The broader gate gained four cases and lost zero against active-only. It gained three and lost one against the ungated mixed reader. Both got four of seven genuinely historical requests right. The intent check mainly protected other requests from irrelevant earlier values. It still succeeded on only 9/23 multi-argument actions. It filled **seven of nine fields that should have been null**, the same count as active-only. The lower-cost mixed reader filled five. None of the five policies exposed a withdrawn target's historical witness. In one example the withdrawn studio tour had no admissible room or badge. The reader supplied *Arrow Loft* and *indigo*, both valid for the similarly named workshop. This identifies an argument-to-record attribution error. [Independent fixture](../../autoresearch/combine-261203/second-time/manifest.json) · [Frozen policies](../../autoresearch/combine-261203/temporal/second/freeze.json) · [Paired results, errors and latency](../../autoresearch/combine-261203/temporal/second/summary.json)

## Meeting summaries

We selected the passage size and the allowance for isolated turns on 24 QMSum queries from 12 meetings. The selected method ranked overlapping 1,536-byte blocks, admitted whole blocks within the 4 KiB limit, and used matching turns only to fill remaining space. The evaluation used 46 different questions from 23 other meetings within the previously used QMSum sample. A blinded joint judge saw the newly generated passage answer and the original hybrid and turn answers in randomized order for each question.

| Meeting reader input | Rubric /4, all 46, missing = 0 | Graded | Reader tokens | Reader USD | Reader p95 |
|---|---:|---:|---:|---:|---:|
| Native hybrid | 1.674 | 42 | 50,621 | $0.008157 | 3.24 s |
| Isolated turns | 1.870 | 44 | 55,613 | $0.009038 | 2.87 s |
| Continuous passages | 2.043 | 43 | 60,863 | $0.010899 | 3.26 s |

Passages recovered 36.2% of annotated five-word sequences, against 33.7% for native and 25.1% for turns. Native had the highest precision among sequences that could be mapped to the transcript. On 39 complete native/passage pairs, the mean rubric difference was +0.282/4 with a 95% meeting-cluster interval of −0.075 to +0.595. On 42 complete turn/passage pairs the difference was +0.190, interval −0.211 to +0.595. The independent lexical comparison also had intervals spanning zero. Passage retrieval is a viable candidate for summaries. Its greater token use and uncertain quality lead call for new meetings before wider adoption. [Frozen evidence evaluation](../../autoresearch/combine-261203/meetings/evaluation.json) · [Blinded answer comparison](../../autoresearch/combine-261203/meetings/live-results.json)

## Larger stores with identical turn-reader inputs

The embedded transcript reader currently verifies up to 256 KiB of source content per projection. We prototyped a SQLite inverted index that preprocesses an approved projection, stores term scores and byte lengths, and reads excerpt text only for the selected turns. The reader payload matched all **532/532** frozen packets, including **302/302** requests over the embedded SDK's projection limit. The largest input was 3.22 MB. This transfers the previously measured answer outcomes exactly when reusing those requests and receipts. It removes the need to rebuild a complete projection on every read.

| Across 532 warm lookups | SQLite index | Prebuilt in-memory turn index |
|---|---:|---:|
| Median local retrieval | 0.34 ms | 0.19 ms |
| p95 local retrieval | 1.15 ms | 1.30 ms |
| Total index construction in this replay | 8.75 s | 4.37 s |

The SQLite projections occupied 378.9 MB for 65.4 MB of distinct-per-build input. Across all queries, 1.79 MB of excerpt data and 7.93 MB of posting lists were returned by SQLite. These are logical payloads with a warm OS cache. The prototype duplicates excerpt text and rebuilds a whole scope on replacement. Its atomic replacement, interrupted write, outer transaction and scope-isolation behavior were tested. A product integration still needs to bind every indexed span to its source revision and visibility, update corrections, retractions and expiration, and reverify the winning spans before returning them. Research-local timings exclude those production checks. [Index measurements](../../autoresearch/combine-261203/disk/result.json) · [Index implementation](../../gluomem_bench/optimization/disk_turn_trial.py)

## Product decision and budget

1. For actions, build a field-level check for the requested record and event. Generate value candidates with source handles, verify their subject, event, status and applicable time, then produce a value or an explicit unknown per field. The broad history gate is a useful comparison for genuine historical requests. The cheaper one-reader mixed packet is another strong control. Evaluate both on new withdrawal and multi-field cases and measure unnecessary exposure along with exact completion.
2. For large histories, integrate index nomination with the native source verification path. Start with a byte-for-byte parity test and lifecycle tests under correction, competing revisions, expiry and withdrawal. Store pointers where possible and measure storage, index maintenance and cold as well as warm query latency.
3. Use fixed character retrieval as the public QA control. Keep passage retrieval as a candidate for summaries. A merged ranking or a model router should earn its added local or hosted cost on new data. The competitor measurements from the previous iteration remain the available native GluoMem, Mem0 and Cognee comparison. This iteration compared components within GluoMem. [Prior native comparison](TURN_RETRIEVAL_TRANSFER.md)

The round settled **$0.056460** across 389,143 hosted tokens, including grading, with **$0.006084** held for one interrupted request. A second interrupted response was charged but lost before persistence and counted as missing. The cumulative $50 campaign has **$27.681385 available** after settled usage, outstanding reservations and the prior allowance. Reused archived calls are excluded from new spend. All 148 benchmark optimization tests passed. The experiments are local prototypes; no production default or deployment was changed. [Budget and matched reader costs](../../autoresearch/combine-261203/accounting.json)
