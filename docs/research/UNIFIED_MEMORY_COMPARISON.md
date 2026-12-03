# GluoMem, Mem0 and Cognee on the same requests

We ran one policy search across LoCoMo, LongMemEval-S, BEAM, MemoryAgentBench and everyday tool actions. We also ran each native memory system on the same timelines and public histories. The former tests which policy generalizes. The latter measures what each product actually stores, retrieves and lets a shared reader accomplish.

## One objective across five families

The search used 154 discovery, 236 validation and 532 confirmation requests. It scores the task the caller actually wanted done. That means the native QA or rubric score on public data and correct tool arguments on everyday actions. We average within history and task before giving each family one fifth of the score. The optimization objective gives 80% weight to this average and 20% to the weakest family. Validation checks regression by family, ability to abstain, action errors and serving cost. A large benchmark cannot outvote a small one. The reader and router receive the user request and eligible memory. Source annotations and expected outcomes are evaluator-only.

GEPA, SkyDiscover AdaEvolve and uniform random search each evaluated eight policies in each of three runs. Across the runs they visited 30 policies. The best initial router switched from word BM25 to character retrieval with density packing when the original packet filled 2 KiB. With the corrected action grader it raised five-family confirmation utility from **62.46% to 65.40%**. The weakest family, MemoryAgentBench, rose from 38.69% to 42.06%. It cost **14.3% more on validation** against a 10% limit. On confirmation it answered only **9 of 12** unanswerable LongMemEval questions appropriately, down from **11 of 12**. GEPA and AdaEvolve tied the random control on the initial search. This result concerns the retrieval policy in the benchmark harness. Native GluoMem below uses the source-first writer and hybrid retrieval. [Search protocol and receipts](../../autoresearch/unified-261203/search/README.md) · [Corrected-score sensitivity](../../autoresearch/unified-261203/search/score-v2-sensitivity/README.md)

We then widened the search to 180 policies using disagreement between local rankings, query-term coverage, score gaps and extra evidence bytes. The optimizers and random control explored 122 policies. The closest candidate, found by random search, reached **65.16%** on confirmation and preserved LongMemEval abstention. It spent **10.51%** more on validation and switched on 322/532 confirmation requests against a predeclared 60% ceiling. Another candidate selected by AdaEvolve reached **65.41%**, but switched on 82.5%. These thresholds are experimental resource choices. The near miss makes the cheaper routing policy worth testing prospectively. [Adaptive routing study](../../autoresearch/unified-261203/search/adaptive/README.md)

The split separates question IDs and histories within each family. The 640 public questions use reader outcomes from an earlier measured archive whose confirmation outcomes had previously been reported. The 282 synthetic requests have freshly measured outcomes in this campaign. Generated action development histories share templates. The independently authored action confirmation has 12 histories. The search results support choosing experiments. A release claim needs new histories.

## Everyday actions on native stores

Each product received 34 original writes, three corrections and three withdrawals across 12 independently authored synthetic timelines. The 84 requests include 71 structured actions and 13 ordinary questions. The same DeepSeek V4.1 Flash reader received at most 4,096 UTF-8 bytes of native evidence. Each product used the same tool-action instructions for the primary comparison. We reran the actions with a neutral short reader because the tool instructions had originally been selected using GluoMem evidence. The shorter run ties GluoMem and Mem0.

| Native system | Correct tool actions / 71 | Neutral reader / 71 | Writer + reader tokens on all 84 | Writer + reader USD | Lookup p95 | Lookup + reader p95 |
|---|---:|---:|---:|---:|---:|---:|
| GluoMem | 63 | 59 | 35,319 | $0.004649 | 9 ms | 2.30 s |
| Mem0 | 60 | 59 | 303,962 | $0.013092 | 43 ms | 2.11 s |
| Cognee | 58 | 54 | 220,705 | $0.029779 | 151 ms | 1.63 s |

GluoMem stored original sources locally and made zero hosted write calls. Mem0 used 274,548 write tokens and Cognee used 94,428. Cognee made the fastest end-to-end asks on this run and the slowest native lookups. The hosted reader dominates the latency. These are paired questions but separate network requests, so the end-to-end ordering can vary. Costs include hosted model usage with provider caching. Local embedding, machine time and storage are excluded. The paired 95% interval for GluoMem minus Mem0 is −2.9 to +13.0 percentage points, and for GluoMem minus Cognee it is −5.5 to +18.6, resampling the 12 histories. [Per-request grades](../../autoresearch/unified-261203/actions/scores.json) · [Corrected grades](../../autoresearch/unified-261203/actions/value-audit.json) · [Paired diagnostics](../../autoresearch/unified-261203/actions/paired-diagnosis.json)

### What failed

For each request we repeated the same reader with the applicable original passages and with empty memory. The source passages were checked against the event chronology, preserved verbatim and limited to the same 4 KiB. The reader with selected sources succeeded on **64/71** actions. Empty memory succeeded on **20/71**, including requests where null or a value in the current request was sufficient.

| Native system | Native failures | Passed with selected sources | Failed with both | Native passed, selected sources failed |
|---|---:|---:|---:|---:|
| GluoMem | 8 | 4 | 4 | 3 |
| Mem0 | 11 | 7 | 4 | 3 |
| Cognee | 13 | 11 | 2 | 5 |

Giving the reader selected evidence changes both content and distractors. A repaired answer alone cannot prove a retrieval miss. We inspected the GluoMem misses against its actual packets.

- **Wrong version.** Asked for the previous Saturday shuttle stop, all three systems returned the current stop. GluoMem's packet omitted the old stop. The reader gave the correct previous stop when supplied with the retained historical source.
- **Evidence already present.** Seven of the eight GluoMem misses had every expected non-null value in the request or retrieved text. For example, the packet explicitly said the Smoke seed trial uses date stamps, and the reader still returned null. In a separate request, the user supplied the confirmed return address and the tool reader again returned null. Relevant evidence can be present alongside a competing project, exception or narrower condition.
- **Correct meaning, wrong tool argument.** GluoMem returned “blue clip” for a field that required “blue.” Mem0 added punctuation to an exact footer. Cognee bundled the envelope and its marking into a single slot. These are consequential for strict APIs. On the separate 13 ordinary questions all three scored 4/13 on exact-string matching, while the expected phrase appeared in 12 GluoMem, nine Mem0 and 11 Cognee responses. Phrase presence is a sensitivity check and can also reward a sentence that contradicts the phrase.
- **Withdrawn memory.** In one Cognee replay, a withdrawn voucher word remained in the retrieved graph text and the reader returned it. GluoMem and Mem0 omitted it on the same request. All three saw the withdrawal before the question. This behavior is specific to the tested native adapters and versions.

The original exact grader matched a forbidden word inside a required JSON field name even when the model correctly returned null. The corrected grader checks the decoded values, preserving the original outputs and the original 62/59/57 counts. The action-oracle audit independently reproduced the frozen packet hashes. [Oracle source audit](../../autoresearch/unified-261203/actions/oracle-audit.md) · [Neutral-reader results](../../autoresearch/unified-261203/neutral/value-audit.json)

## Public native comparison

The frozen panel uses one source history per dataset, selected by size before looking at answers. All products received the exact same 297 ordered pages, local MiniLM embeddings, a 4 KiB evidence ceiling, the same reader and the same native grades. The adapters preserve the published dates in the original text. The transport also assigns synthetic timestamps to order writes. GluoMem can surface that ordering metadata in its evidence representation. The public stores are separate from the synthetic histories. LoCoMo, LongMemEval-S and MemoryAgentBench were ingested in full. The BEAM panel used the first 67 of 238 turns, or 23.9% of source bytes. [Frozen public roster](../../autoresearch/unified-261203/public/freeze.json) · [Protocol](../../autoresearch/unified-261203/protocol.md)

| Task | GluoMem | Mem0 | Cognee | Empty memory |
|---|---:|---:|---:|---:|
| LoCoMo, 8 questions | 1/8 | 5/8 | 5/8 | 0/8 |
| LongMemEval-S, 1 question | 1/1 | 1/1 | 1/1 | 1/1 |
| BEAM, 8 questions, mean task utility | 54.2% | 68.9% | 65.6% | 40.4% |
| MemoryAgentBench, 8 questions | 2/8 | 2/8 | 4/8 | 0/8 |
| Four-family macro | 47.9% | 64.1% | 69.5% | 35.1% |

All 75 native answers were graded. Cognee scored higher than GluoMem on eight questions and lower on one, with 16 ties. Against Mem0, Cognee scored higher on five, lower on three and tied on 17. The four-family macro gives a quarter of its weight to a single LongMemEval question that empty memory also answered correctly. This pilot distinguishes failure modes but cannot establish a market ranking. [Matched native scores and receipts](../../autoresearch/unified-261203/public/analysis.json) · [Comparison figure](../../autoresearch/unified-261203/comparison.png)

For **13 of the 25** questions, all annotated passages fit within 4 KiB and belonged to the admitted history. Replacing native evidence with these passages raised mean per-question utility by **38.5 points for GluoMem**, **0.0 for Mem0** and **7.7 for Cognee**. One further annotated BEAM control used a passage outside the admitted prefix, two sets exceeded the reader cap, and nine questions lacked usable turn-level annotations. The 13 paired controls cover three public families. An average of zero for Mem0 permits offsetting wins and losses.

The earlier 150-question LoCoMo comparison used all 31 sessions of a different conversation, an earlier GluoMem writer and a larger context budget. Mem0 answered 118, Cognee 89 and that GluoMem configuration 62. Comparing these historical results with the present action counts illustrates how much the workload changes the ranking. [Earlier matched LoCoMo study](DEEPSEEK_LOCOMO_COMPARISON.md)

An independent reviewer read the eight LoCoMo questions and all 24 native packets. They found sufficient evidence in **one of eight GluoMem packets**, **three Mem0 packets** and **four Cognee packets**. Every packet marked sufficient led to a correct answer. Three partial packets also received credit. In one case the annotated passage lacked an identifying follow-up that Mem0 and Cognee both found. These single-reviewer judgments and this history's small size limit generalization. [Per-case evidence review](../../autoresearch/unified-261203/public/locomo-evidence-review.md)

Mem0 completed all 297 native writes and produced at least one native action on 281 pages. The 16 pages with no action show where a fact extractor may discard input. GluoMem admits all pages as local source records. Cognee creates a graph from the pages. Public API costs are specific to this write-heavy workload, the 2,100-byte page size and provider caching. A long-lived store serving many more reads can have a different cost ordering. The per-system reader and ingestion costs below distinguish those effects.

| Public run, 297 writes and 25 questions | Hosted write USD | Reader USD | Total serving tokens | Total serving USD | Grader USD | Query p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|
| GluoMem | $0 | $0.003589 | 26,582 | $0.003589 | $0.003273 | 0.88 / 2.21 s |
| Mem0 | $0.124986 | $0.001695 | 2,886,225 | $0.126681 | $0.003315 | 1.01 / 2.59 s |
| Cognee | $0.333367 | $0.004911 | 2,000,977 | $0.338278 | $0.003028 | 1.29 / 7.64 s |

Cognee tokens and spend are settled amounts. Two ambiguous dispatches retain $0.65 in additional budget reservations. Three Cognee jobs reported ingestion warnings after writing their stores. We verified the original persisted pages and read those stores locally, without rewriting or rebilling them. LongMemEval's graph build took about 61 minutes for 161 pages and one question. Mem0's shorter answer packets made it the cheapest public reader, while its extraction cost dominated its total. [Ingestion and recovery audit](../../autoresearch/unified-261203/public/cognee/ingestion-audit.json)

The public comparison, including both controls and grading, settled **$0.483509** against its $8 limit. This entire iteration settled **$0.579035** and retained **$1.280990** in reservations, including $0.630990 from an earlier unsuccessful dispatch. The cumulative campaign has **$29.021081 available under the $50 ceiling** after settled usage, pending reservations and its prior allowance. The earlier archived reader outcomes incurred their charges in those earlier campaigns. [Budget reconciliation](../../autoresearch/unified-261203/public/analysis.json)

## What to optimize next

1. **Conversational evidence.** Preserve the cheap local source-first write. Test speaker/date indexing and a bounded adjacent-turn lookup when a retrieved turn contains an unresolved reference. Let GEPA and AdaEvolve search the lookup trigger, packing budget and reader instructions together. Measure supporting-evidence sufficiency, final QA utility, p95 latency and hosted tokens. A loosely related second lookup can add distractors, so include a fixed single-read control.
2. **Decisions and time.** Test whether a scoped lookup of a retained previous version fixes historical questions while still honoring withdrawals. For known tool calls, resolve each argument using current-request instructions and eligible memory. Where the caller declares an enum, validate against that enum. Measure exact actions, unsupported fills, false abstentions and withdrawn values separately from semantic QA. Preserve consent and source validity for every candidate.
3. **Prospective confirmation.** The broader archive inventory found prior use of all 10 LoCoMo histories, 20 BEAM histories and ten independent non-LongMemEval MemoryAgentBench components. Historical manifests cover all 500 LongMemEval-S questions. The old question has been seen even where successful ingestion of its full source is unknown. Retain these releases as a regression suite. Collect new whole source histories and independently authored everyday workflows, exclude source and question aliases, and freeze one candidate and its controls before opening grades. [Fresh-source inventory and sampling plan](../../autoresearch/unified-261203/search/fresh-history-audit.md)

## Verification

All 134 optimization tests passed, and Ruff passed on the unified experiment modules. Reading the finished native receipts verified 297 admitted pages and 25 graded public answers per system. The full repository run also surfaced 15 driver checks that require the test-only private runtime. Their three test modules passed when run with the matching private imports (48 passed, two skipped). Three other assertions remained red, two on Serbian/English mock retrieval and one on a quarantine fixture. A separate offline replay using this study's real MiniLM encoder retrieved the correct evidence first on four of six Serbian/English probes and put current evidence before stale evidence on one of two conflict checks. This is an additional small retrieval diagnostic outside the five-family objective. [Multilingual replay measurements](../../autoresearch/unified-261203/search/multilingual-transfer.md)
