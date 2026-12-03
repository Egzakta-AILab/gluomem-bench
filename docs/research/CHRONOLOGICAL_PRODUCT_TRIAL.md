# Chronological memory and action execution

The [subsequent source-first experiment](FIELD_PRODUCT_ITERATION.md) implemented a new chat writer and measured it against this retrieval baseline on fresh histories.

**Decision. Keep GluoMem's current defaults.** In short histories, its two optimized readers tied a version-aware Mem0 diagnostic at 96/108. With competing records, the optimized readers reached 29/36, Mem0 ordinary search 31/36, and version-aware Mem0 35/36. The most specific GluoMem failure was missing a second requested setting that had been written successfully. Acquisition also dominated API spend on the longer streams. [Matched scorecard](../../autoresearch/chrono-product-261203/chronological-results.tsv)

Three native products received the same invented user updates, corrections, withdrawals and subsequent action requests. DeepSeek V4.1 Flash read up to 4,096 UTF-8 bytes of retrieved evidence and filled in one or two JSON tool arguments. Action success requires the exact values of all requested fields, including null when appropriate. All writes and reads proceeded in time order inside isolated local stores. The benchmark scored the returned tool arguments; it did not invoke an external tool. [Frozen protocol](../../autoresearch/chrono-product-261203/protocol.md) · [Input streams and generator](../../gluomem_bench/optimization/chrono_actions.py)

## Short histories

The final panel comprised 12 histories, each with two standing sources, a correction, a withdrawal and nine requests. Three of eight workflow types were absent from training. GluoMem's character retriever delivered the same set of passages as its hybrid incumbent for all 108 requests. It changed their order on 33, with zero change in which actions succeeded. Both reader variants shared the same opt-in expansion of version history on explicit historical requests.

| System and read policy | Exact actions / 108 | Total tokens | Write + reader USD | Lookup + reader p95 |
|---|---:|---:|---:|---:|
| Empty reader | 46 | 10,194 | .001641 | 1.20 s |
| GluoMem hybrid | 94 | 68,983 | .011020 | 1.15 s |
| GluoMem character | 94 | 68,983 | .011109 | 1.13 s |
| GluoMem GEPA or AdaEvolve | 96 | 73,291 | .011411 | 1.15 s |
| GluoMem matched random search | 95 | 73,833 | .011762 | 1.06 s |
| Mem0 ordinary search | 86 | 206,138 | .005340 | 1.39 s |
| Mem0 with historical lookup, secondary replay | 96 | 206,997 | .005382 | — |
| Cognee scoped graph search | 83 | 206,155 | .024845 | 1.36 s |

The cost column charges each system for one accepted acquisition and the reader it would have invoked on all questions. Input cache pricing explains why total tokens and dollars can rank systems differently. The inferred actions used real DeepSeek calls, and the products used the same pinned local MiniLM embedding model. GluoMem's optional reranker was disabled. Native storage totaled 42.7 MB for GluoMem, 0.99 MB for Mem0 and 51.7 MB for Cognee across the 12 fresh stores. Storage sizes include engine overhead at this small scale. GluoMem native write latency was 1.80 s median for initial writes and 1.34 s for corrections. [Standalone lifetime accounting](../../autoresearch/chrono-product-261203/lifetime.json) · [GluoMem acquisition](../../autoresearch/chrono-product-261203/gluo/metrics-holdout.json) · [Competitor acquisition](../../autoresearch/chrono-product-261203/competitors/cost-by-product.json)

**Historical recall changes the ranking.** GluoMem follows an explicit historical request into the SDK's retained lineage. Ordinary Mem0 and Cognee search each scored 0/12 on those requests. For Mem0, a separate as-of replay located the corrected native record from the original retrieval and exposed its previous version through `Memory.history`. The reconstruction excluded operations after the historical query. It recovered 10/12 actions, tying the optimized GluoMem reader on the combined panel at under half its API spend. Cognee's tested graph interface exposes the current document after replacement; we found no equivalent per-document version lookup there. The historical routing in this experiment is a benchmark adapter using request wording. Recognizing arbitrary requests for a past state remains an open product problem. [As-of lineage and query identity](../../autoresearch/chrono-product-261203/competitors/history-probe.jsonl) · [Historical scores](../../autoresearch/chrono-product-261203/competitors/history-probe-results.json)

**Failure examples.** On the short panel Cognee completed all 12 current, corrected and two-field requests. It also returned superseded or withdrawn values on four actions. Two were after withdrawal in one history: the reader supplied the earlier paper stock when asked for the current stock. Mem0 and both GluoMem retrieval variants returned zero forbidden values and passed all 12 withdrawal actions. On GEPA's reader, ten of the twelve exact failures were shortened catalog names, for example `ash` where the tool contract required `ash stock`. A diagnostic resolved unique whole-word prefixes against each field's declared value catalog, without changing primary scores. [Action outcomes by task](../../autoresearch/chrono-product-261203/results.json) · [Catalog-value diagnostic](../../autoresearch/chrono-product-261203/argument-diagnostic.json)

## What the optimizers learned

GEPA with GPT‑6.1 Terra reflection, SkyDiscover AdaEvolve, and random search each evaluated six configurations, including the common incumbent. Fifteen distinct configurations were scored on the same 24 development actions spanning all nine tasks and ten training histories. Candidates could vary the SDK write policy (ordinary extraction, raw storage or review), retrieval (hybrid, character, lexical or a hybrid shortlist followed by character ranking) and reader instructions. The train objective used actual DeepSeek action outcomes. Terra received aggregate feedback. Search reused identical writes and requests; $0.042102 was accounted for across 280 DeepSeek and five Terra calls.

All three methods improved from 20/24 to 22/24 and retained the incumbent writer. GEPA chose the hybrid retriever with instructions to resolve each field at the requested time; AdaEvolve chose the same instructions after character-ranking a hybrid shortlist. These delivered byte-identical reader inputs on all 108 short-history questions, so their tie is exact. The change from 94/108 to 96/108 was five improvements and three regressions. The 95% history-resampling interval spans −3.70 to +6.48 percentage points. The learned reader followed the irrelevant-only requests more reliably and missed several exact current values. Random search selected verification instructions and reached 95/108. [Frozen nominees and settings](../../autoresearch/chrono-product-261203/search/freeze.json)

A separate GEPA experiment allowed Terra to rewrite three actual text components: event-claim extraction, consolidation of conflicting claims, and the final reader. Both proposed edits were observed in outgoing extraction, consolidation and reader calls. On 27 training actions the incumbent scored 22 at $.002204 for writes and reads. One revision scored 23, at $.003107 (+41.0%), exceeding the predeclared 10% cost limit. The other scored 21 at $.002366. Neither qualified to open the reserved development histories. The two-proposal experiment cost $.021453 including reflection. [Free-text writer decision and prompts](../../autoresearch/chrono-product-261203/text-gepa/freeze.json)

## Interference from neighboring projects

After observing that the two short-history retrievers returned identical evidence sets, we froze a separate stress panel with four fresh projects, 16 additional standing sources per history, deliberately similar names, and 36 action requests. The measured GluoMem stores contained 12.8–16.9 KB of eligible formatted evidence, against a 4 KiB packet limit. The three previously chosen optimizer policies were applied without retuning. [Stress protocol and corpus](../../autoresearch/chrono-product-261203/stress/protocol.md)

| System | Exact actions / 36 | Total tokens | Write + reader USD | Lookup + reader p95 |
|---|---:|---:|---:|---:|
| Empty reader | 16 | 3,419 | .000600 | 1.41 s |
| GluoMem hybrid | 28 | 467,873 | .080174 | 1.20 s |
| GluoMem character | 29 | 479,828 | .081542 | 1.09 s |
| GluoMem GEPA or AdaEvolve | 29 | 469,309 | .079798 | 1.11 s |
| GluoMem random-search nominee | 30 | 481,445 | .081829 | 0.90 s |
| Mem0 ordinary search | 31 | 657,160 | .019533 | 2.90 s |
| Mem0 with historical lookup, secondary replay | 35 | 657,441 | .019620 | — |
| Cognee | 28 | 254,854 | .044584 | 1.36 s |

**The missing evidence was identifiable.** GluoMem's character retriever changed the evidence set on all 32 nonempty requests. Its median packet grew from 2,424 to 3,740 bytes, and its retrieval-only p95 fell from 24.9 to 8.3 ms. Both retrievers supplied all needed values for the same **14/20** memory-dependent tasks. Three projects each lost a still-active secondary setting on two requests. All three settings had a verified witness at intake. For the incumbent, these settings were absent from the native shortlist before packing. This measurement does not distinguish ranking from packing in the full-source character arm. Mem0 ordinary search succeeded on all eight of these two-field requests. [Verified source and latency diagnostics](../../autoresearch/chrono-product-261203/stress/gluo/metrics-holdout.json)

**A withdrawn value and a neighbor's still-active value are different failures.** None of the GluoMem arms returned a withdrawn primary value in a post-withdrawal packet. Nevertheless, the incumbent and both learned readers supplied the wrong project's setting on three actions. For example, after withdrawal a reader used the neighboring project's `vault wicket` for the target project. The plain character and random arms recorded zero wrong-project outputs on this small panel. Cognee served a withdrawn target value in one post-withdrawal packet, and returned one inapplicable target version. Ordinary Mem0 recorded zero in each category. A historical follow-up using the same as-of method recovered all 4/4 of Mem0's original misses on the stress historical requests. The remaining error was on the irrelevant-only request. [Task breakdown and failure classification](../../autoresearch/chrono-product-261203/stress/results.json) · [Mem0 historical control](../../autoresearch/chrono-product-261203/stress/competitors/history-probe-results.json)

**Write cost drove the difference.** Acquiring the 80 stress mutations cost GluoMem $.076548 across 363 model calls, Mem0 $.016673 across 72, and Cognee $.040223 across 156. GluoMem spent 96% of the GEPA arm's lifetime API cost on writes. Reader p95 favored GluoMem over ordinary Mem0 in this run; the experiment does not establish a production latency SLA. The Mem0 historical rows use as-of snapshots and replay only the historical reader calls. Their end-to-end p95 is unavailable. [Stress lifetime costs](../../autoresearch/chrono-product-261203/stress/lifetime.json) · [Native competitor receipts and timings](../../autoresearch/chrono-product-261203/stress/competitors/cost-by-product.json)

## Product implications

1. Give the retriever a way to request evidence per missing field, scoped to the subject of the action. Verify that the second source reaches the shortlist, both fields are correctly applied, and a neighboring subject cannot fill an unknown value. Benchmark this against the frozen single-retrieval policy at equal packet size.
2. Reduce model calls on write. Test batched claim extraction and consolidation, and a raw-source fallback on low-value writes. Charge all writes over the lifetime of the stream. Include corrections, safe silence and preservation of independent facts in the fitness function.
3. Retain explicit version-aware reads and test them with natural wording. Measure action success alongside a separate schema-resolution check, so an exact tool argument, a recoverable shortened enum, and a wrong-project value produce different training feedback.

These panels contain 144 held-out actions over 16 invented histories. The interference comparison has four independent histories; the tasks within a history are related. The same DeepSeek SKU, local embeddings, explicit source mutations, deterministic action grading and 4 KiB cap make the comparison reproducible. They leave model transfer, organic corrections and natural user traffic untested.

**Execution and budget.** Eight frozen arms produced 1,152 arm/question outcomes. Per-arm costs attribute a full reader charge even when an identical input on the same question shared an answer. The ledger pays that call once. Two early Cognee histories were repeated after a result-serialization issue; all 14 superseded provider requests are included in iteration spend, and the comparison uses the accepted replays. A sandbox DNS failure left one $.319488 write reservation. At completion, $.282952 was settled across this iteration, with $.602440 maximum exposure and $33.407449 available under the shared $50 ceiling. The full reader and grade replay was verified locally. [Budget reconciliation and final state](../../autoresearch/chrono-product-261203/handoff.json)
