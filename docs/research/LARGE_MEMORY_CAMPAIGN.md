# What transferred in the larger GluoMem campaign

December 3, 2026

The largest accuracy gain came from supplying original conversation passages alongside GluoMem’s native memory. We implemented the approach in the embedded SDK. On 48 questions from a source-first store, the new SDK path answered **24 correctly**, existing native recall answered **12**, Cognee **17** and Mem0 **29**. The new path used more reader tokens. Separately, a one-call verifier improved action completion and a hybrid semantic retriever improved meeting answers. Terra-reflected AdaEvolve saved 12% of tokens on seven families and lost almost six points on LoCoMo.

## What the campaign covered

| Experiment | Coverage | What was held out |
|---|---|---|
| Passage ranking and packing | 2,143 discovery, 392 validation and 3,376 transfer questions across LoCoMo, LongMemEval, BEAM and MemoryAgentBench, followed by 192 live questions × three policies | The live questions and source groups are disjoint from this experiment’s discovery and validation. All 192 question IDs were new to recorded hosted answers. Only 46 came from groups absent from earlier hosted runs. |
| Actions and revisions | 160 prior development actions, then 299 new actions with 491 fields across 32 fictional workflows | New histories and names with varied ingestion order, corrections, updates, explicit overrides and withdrawals. The new workflows share a generator grammar. |
| Answering questions about meetings | 211 questions across 35 QMSum meetings, each answered under four evidence policies | 145 questions across 24 meetings held out from this experiment’s selection. All 211 questions are outside the prior 70-question roster. Some meetings have been used in earlier work. |
| Personalized responses | 385 four-choice requests across 82 PersonaMem-v2 personas and ten tasks, including writing and advice | 257 requests across 55 held personas. Included publisher-marked nonsensitive cases with a locally available 32K history and uniquely aligned evidence. Follow-up comparisons reuse these people. |
| Shared evidence-budget decision | Seven task families, 191 discovery, 207 validation and 934 confirmation cases | Historical answer pairs from five task families, combined with new answer pairs from the meetings and preference tracks. This is a replay of actual model responses. |
| Native products | Same-model, 4 KiB comparison of GluoMem, Mem0 and Cognee | The 150-question LoCoMo panel reuses one 31-session history and previously frozen retrieval. A separate panel reopens or rebuilds native stores for new queries. |
| Embedded serving | 256, 4,096, 16,384 and 49,997 eligible events, including two full-size runs at the admission limit | Synthetic source records with explicit mutations, a fixed offline embedder and byte-exact reference packets. |

Live readers used the same pinned `deepseek/deepseek-v4.1-flash-1017` through OpenRouter with provider data collection denied. Evidence was bounded by UTF-8 bytes. The experiments have different native metrics. QMSum uses a 0–4 rubric, actions require all fields to be correct, and PersonaMem uses publisher-defined four-choice responses. Only the joint experiment normalizes native task scores for optimization.

## Where the improvement comes from

### Tool actions

| Policy | Exact actions /299 | Correct fields /491 | Unknown fields filled /80 | Standalone USD | Pipeline p95 |
|---|---:|---:|---:|---:|---:|
| Current evidence only | 189 | 328 | 41 | 0.0143 | 1.61 s |
| Earlier history gate | 217 | 372 | 41 | 0.0277 | 2.77 s |
| One-call field verifier | 238 | 405 | 28 | 0.0193 | 1.36 s |
| Earlier gate followed by the one-call verifier | 228 | 387 | 28 | 0.0311 | 2.56 s |
| Draft plus independent repair | 242 | 410 | 28 | 0.0380 | 2.67 s |
| Disagreement review with literal subject proof | 223 | 389 | 6 | 0.0447 | 3.35 s |

The one-call verifier gained 21 exact actions over the earlier history gate and saved 31% of its cost. The paired history-bootstrap interval for the gain was +2.3 to +11.8 percentage points. A second call bought four additional exact actions. Both verification variants supplied eligible older evidence on 112 of 240 nonhistorical requests. All withheld withdrawn sources and avoided the enumerated withdrawn values. Requiring a literal subject reduced wrong fills further, but gave 59 false abstentions and completed only nine of 59 historical actions. Before autonomous execution, the next target is deciding for each field whether the old fact is applicable to this entity, time and request. [Field results, failure counts, citations and receipts](../../autoresearch/scale-261203/fields/README.md)

We then put the earlier history gate **before** the one-call verifier. This combination reduced nonhistorical exposure from 112/240 to **0/240**, retained the verifier’s 28 unsupported fills, and completed 228 actions. It lost ten exact actions versus the verifier with broad access (paired 95% interval −6.0 to −1.0 points). It gained 11 over the earlier gate with its original reader (0.0 to +7.7). Its standalone cost includes routing. This is a concrete option where older material should stay out of the reader’s context. It confirms the remaining unknown-field problem persists even with the history gate. The experiment reused the same 299 requests after the initial comparison. [Combined policy and billing](../../autoresearch/scale-261203/fields/holdout-gated-verifier/summary.json)

### Public questions

Both GEPA seeds selected a hybrid that combined word, character, phrase and contextual signals. Across GEPA, SkyDiscover AdaEvolve and a matched random search, 96 evaluations exercised 69 distinct configurations. The transfer proxy scored 1,860 of 3,376 questions. The hybrid beat the fixed character-density policy by 0.76 percentage points on that proxy.

| Evidence policy | Four-corpus native answer score | Reader tokens across 192 questions | Reader p95 | Reader and grading USD |
|---|---:|---:|---:|---:|
| Fixed character density | **64.35%** | 237,231 | 4.68 s | 0.0613 |
| Fixed best turns | 61.24% | 220,354 | 3.17 s | 0.0536 |
| Selected hybrid | 58.24% | 233,354 | 3.19 s | 0.0623 |

The hybrid’s paired difference against character density was −6.11 points, with a history-bootstrap 95% interval of −10.11 to −2.30. Its largest native loss was on LoCoMo. One hybrid BEAM response lacked a usable grade and counted as zero. Best turns led on three of the four individual corpora, then lost roughly 20 points against character density on BEAM. The reported latency is hosted reader latency under this run’s scheduling. Include answers and abstention in the promotion objective and use reference containment to diagnose retrieval. [Public QA experiment](../../autoresearch/scale-261203/retrieval/README.md)

A conservative source audit could attribute one of the 23 graded losses against character density. On a LongMemEval question, the hybrid dropped the short answer literal and the control retained its annotated turn. Twenty-two remain unresolved. Only 16 of the 192 questions had references and annotations suitable for this test. For the others, a missing reference phrase can reflect paraphrasing or a multi-step answer. Preference oracle controls below offer a stronger separation of retrieval and decision errors. [Failure audit](../../autoresearch/scale-261203/retrieval/failure-audit.json)

### Real meeting questions

The semantic policy combines BM25, a local MiniLM embedding and neighboring turns. Its parameters were selected by annotated evidence overlap on development meetings. On the 24 held meetings it scored **2.36/4**, against **1.98** for overlapping blocks, **2.05** for lexical retrieval and **2.02** for the 2 KiB semantic policy. The 4 KiB semantic policy beat blocks by 0.37 points, with a paired meeting-bootstrap 95% interval of +0.18 to +0.56. It won 57 questions, tied 56 and lost 32. Specific and general questions both improved. The 140 fully graded pairs also favored semantic retrieval.

The semantic and block readers used 184,708 and 186,023 tokens respectively on these 145 questions. Their reader costs were $0.0329 and $0.0304, and p95 latencies were 3.38 and 3.46 s. A blinded same-model judge compared shuffled responses against the reference. Mean ROUGE-L slightly favored blocks (0.171 versus 0.166), so a human review of the disagreements would directly test the judge’s preference. [Meeting scores and per-task metrics](../../autoresearch/scale-261203/transfer/meetings/results.json)

### Personalization

All 1,925 responses from the original direct-choice reader parsed. The scores below average accuracy across the 55 held personas. The publisher’s evidence is an annotated snippet clipped to 4 KiB. It serves as a diagnostic intervention.

| Evidence supplied | Direct choice | One-sentence explanation then choice |
|---|---:|---:|
| Empty | 24.3% | 17.0% |
| Lexical, 4 KiB | 31.3% | 29.5% |
| Hybrid semantic, 2 KiB | 31.2% | 28.6% |
| Hybrid semantic, 4 KiB | 28.2% | 32.3% |
| Hybrid with extra weight on user-authored turns | **33.8%** | 31.5% |
| Publisher-selected snippet | **45.5%** | **64.3%** |

The change in reader format and output allowance raised accuracy by **18.8 points** with publisher evidence, paired 95% interval +11.3 to +26.7. With the semantic packet the gain was 4.1 points and its interval included zero. The explained semantic reader consumed 342,714 tokens, cost $0.0422 and had 2.38 s p95 latency. The direct reader used 314,706 tokens, cost $0.0261 and had 1.44 s p95. These follow-ups were motivated by the original aggregate and use the same held people. [Direct responses](../../autoresearch/scale-261203/transfer/persona/results.json) · [Explained responses](../../autoresearch/scale-261203/transfer/persona-explained/results.json)

A separate 18-setting local search tested additional weight on user-authored turns, explicit preference phrases and neighboring passages. The development winner added 30% weight to user turns, selected zero explicit-phrase bonus and gave neighbors 0.3 weight. It reached **33.8%** with the direct reader, +5.6 points over the original semantic retriever (95% interval +1.8 to +9.1). Against lexical retrieval its +2.5-point interval crossed zero. Adding the explained reader to the new retriever yielded **31.5%**, increased reader cost from $0.0269 to $0.0438, and raised p95 from 1.00 to 2.39 s. The two individually promising changes did not compound on retrieved evidence. [User-turn weighting](../../autoresearch/scale-261203/transfer/persona-profile/results.json) · [Combined reader and retriever](../../autoresearch/scale-261203/transfer/persona-profile-explained/results.json)

The semantic policy included **zero annotated source turns on 167/257 requests**. Among those 167, switching the explained reader to publisher evidence converted 77 wrong choices to correct and 11 correct choices to wrong. Fifty stayed wrong with either source and one pair was incomplete. Among the 90 requests with some annotated overlap, switching to publisher evidence still corrected 19 and broke seven. This points to three separately testable costs: finding the relevant exchange, preserving enough of that exchange when packing it, and interpreting it correctly. [Matched operations on identical requests](../../autoresearch/scale-261203/transfer/paired-analysis.json)

### A unified objective across seven families

GEPA, AdaEvolve and uniform random search each ran three seeds with 24 evaluations per seed. The original run evaluated 164 distinct policies in a 360-policy space. Policies could only see the request and the short packet. Search rewarded token savings and equal-family task utility, with limits on the worst family, abstention and recorded action errors. Ten distinct nominees advanced. Zero passed every validation gate.

On 934 confirmation cases the selected challenger saved **7.2%** of reader tokens, lost **1.22 points** of normalized macro quality and lost **5.92 points** on LoCoMo. The preregistered thresholds were 10% savings, at most one point macro loss and at most four points of loss in any family. Always choosing the 2 KiB packet saved **37.7%** but lost **3.88** macro points and **11.48** in its worst family. The unified objective identified a real trade-off. The search could only change the byte allowance. Changing what the first 2 KiB contains and allowing a targeted second retrieval would give future candidates a way to resolve it. [Objective](../../autoresearch/scale-261203/joint/design.json) · [Selection](../../autoresearch/scale-261203/joint/selection.json) · [Scores](../../autoresearch/scale-261203/joint/results.json)

The reproducibility check found that the SkyDiscover worker sampled set-backed populations with random migrant IDs. Pinning worker hashing and deriving those IDs from the search seed reproduced all nine outputs across two parent hash seeds. The deterministic run recovered the original challenger and confirmation scores. An alternate challenger observed during diagnosis saved 5.67%, which also fell below the preregistered threshold. [Replay audit](../../autoresearch/scale-261203/joint/replay-hash-seed.json)

The joint router uses the earlier everyday action panel, where both packet sizes had already received real answers. The 299-action fixture supplies a separate verification and safety test. Its 28 unsupported fills illustrate why an equal-family macro score still needs an explicit field-level error budget and separate checks for exposure to outdated facts.

### Widening the search with a reflection model

We gave GEPA and SkyDiscover AdaEvolve a two-rule search space that could combine conditions on request and packet features. GPT-6.1 Terra received aggregate discovery measurements and candidate settings. Two seeds and 24 settings per method, including matched random search, exercised 135 distinct policies. Terra supplied 18 reflections, of which 16 were accepted for discovery. The original 191/207/934 splits and promotion gates stayed fixed. This second analysis reused the archive after its aggregate results had been seen.

| Validation-selected method challenger | Confirmation token savings | Change in seven-family quality | Largest family loss |
|---|---:|---:|---:|
| GEPA with Terra | 7.82% | −1.40 points | 5.92 points |
| AdaEvolve with Terra | **12.00%** | −1.49 points | 5.92 points |
| Uniform random | 4.56% | −0.22 points | 1.63 points |

AdaEvolve cleared the token target and lost too much on LoCoMo. The random control found the highest discovery fitness at both seeds. None of the validation nominees met every gate. Terra used 18 actual calls, with $0.200314 accounted at the conservative rate ceiling and $0.051193 estimated at standard rates. The experiment reused measured reader responses. A stronger objective alone cannot give a byte-budget router access to evidence absent from both packets. [Reflected optimizer and held scores](../../autoresearch/scale-261203/joint-reflection/results.json)

## Embedded index

The embedded SDK now supports building and replacing a receipt-backed transcript index and reading it with an explicit scope. It rechecks source visibility and verifies the selected excerpt against its source. At 16,384 events the index added 9.18 MB, or 7.83% over the native database. The initial sweep matched 285/285 reference packets and mutation checks. It identified a 17.94 s replacement cost. Bulk deletion of obsolete index units reduced this to **2.81 s**, an 84% reduction on a fresh store of the same size. A WAL test verifies that a withdrawal can commit during an indexed read and that the next read sees it.

We then changed the read path. A term with no postings can immediately return empty. If every matching term identifies the same unit, SQLite can retrieve that unit directly and still check its scope, lifecycle, provenance and source digest. At 16,384 events, median warm lookup for a rare identifier fell from **141.20 to 0.093 ms** and a miss from **142.92 to 0.022 ms**. The reopened rare identifier took 2.50 ms. Common terms still require full eligible-corpus statistics and took 228 ms warm. All 190 static and mutation comparisons matched. These are local retrieval timings. [Paired-size measurements](../../autoresearch/scale-261203/index/query-refinement.json)

New revisions require explicit admission. Withdrawal suppresses serving while derived postings can remain until replacement or drop. Concurrent throughput, cold OS cache and substantially larger real histories remain open measurements. [Index implementation, limits and benchmarks](../../autoresearch/scale-261203/index/README.md)

Two runs exercised the **50,000-receipt limit**. Each indexed 49,997 eligible events (99,994 units, 27.06 MB of source), supplied a foreign and a pending-review receipt, then added the final revision receipt on replacement. Storage grew by 30.40 MB over a 354.25 MB native database. Ingestion took 142–143 s, build 17.7–19.5 s and replacement 18.4–19.5 s. Warm rare-identifier lookup was 0.10 ms, a miss was 0.033 ms, and the common two-term query took **758–760 ms**. Both runs passed all 95 reference and mutation checks apiece. The two measurements describe repeatability of the large fixture. The separate 16,384-event study measures the query optimization against its previous implementation. [Capacity run](../../autoresearch/scale-261203/index/capacity.json) · [Full-size repeat](../../autoresearch/scale-261203/index/capacity-refinement.json)

## GluoMem, Mem0 and Cognee

All three systems were evaluated using the same frozen questions, 4 KiB evidence ceiling and pinned DeepSeek reader. Each native product controlled its own ingestion and retrieval in the original run. The first table measures fresh answers and grading on the archived ordered evidence from one 31-session LoCoMo conversation. Costs exclude the prior ingestion and local infrastructure.

| System | Correct /150 | Single-hop /83 | Temporal /34 | Multi-hop /20 | Open-ended /13 | Reader tokens | Reader p95 | Reader + judge USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GluoMem | 60 | 49 | 5 | 4 | 2 | 62,862 | 1.91 s | 0.00995 |
| Mem0 | **115** | **75** | **26** | **9** | **5** | 90,341 | 1.61 s | 0.01212 |
| Cognee | 79 | 60 | 8 | 6 | 5 | 167,670 | 2.54 s | 0.02061 |

Mem0 beat GluoMem on 59 questions and lost to it on four. Temporal recall was a particularly large gap. Reducing the ceiling from the prior 8 KiB shortened 115 Cognee packets and zero GluoMem or Mem0 packets. GluoMem and Mem0 still changed five net answers across runs. Stochastic reader or judge variation therefore contributes to changes from earlier comparisons. [Native results and receipts](../../autoresearch/scale-261203/native/README.md) · [Original ingestion costs and timings on the unified pilot](UNIFIED_MEMORY_COMPARISON.md)

**Ingestion changes the economics.** On the first LoCoMo history, the original claim-based GluoMem writer used 594 hosted calls, $0.1280 and 17.08 minutes. Mem0 used 31 calls, $0.0167 and 1.80 minutes. Cognee used 213 calls, $0.0467 and 12.36 minutes. The archive also records seven superseded or scrubbed event envelopes, which limited subsequent GluoMem evidence. The later source-first GluoMem writer used by the second panel admitted 297 pages locally for zero hosted write cost. On those same 297 pages Mem0’s archived hosted write bill was $0.1250 and Cognee’s was $0.3334. Cheap ingestion helps, but GluoMem still trailed on the second history. [Original LoCoMo stage costs](DEEPSEEK_LOCOMO_COMPARISON.md) · [Source lifecycle trace](EVERYDAY_MEMORY_RESEARCH.md) · [Source-first ingestion comparison](UNIFIED_MEMORY_COMPARISON.md)

We then rebuilt GluoMem from the original 297 admitted source pages and reopened copies of the Mem0 and Cognee stores. All 73 prior packets used for verification matched byte for byte. Exact source matching admitted 62 additional questions, including 48 from a second LoCoMo conversation. Another 48 MemoryAgentBench candidates shared a label with the admitted source but contained different text and were excluded. The original LongMemEval history had no additional questions. The BEAM store contained the same 67 of 238 source turns as in the earlier matched pilot.

| System | Second LoCoMo /48 | MemoryAgentBench /8 | BEAM mean utility on 6 | Native lookup p95 | Reader p95 | Reader tokens | Reader + grading USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| GluoMem | 14 | 3 | 43.3% | **8 ms** | 2.54 s | 55,708 | 0.01021 |
| Mem0 | **32** | **6** | 43.3% | 33 ms | 2.06 s | 29,219 | 0.00661 |
| Cognee | 19 | 4 | **56.7%** | 295 ms | 2.47 s | 76,112 | 0.01227 |

All 186 answers received a grade. GluoMem’s native lookup was quickest. On this mix Mem0 also sent the fewest reader tokens and had the lowest hosted bill. On the second LoCoMo conversation, Mem0 won 21 head-to-head questions against GluoMem and lost three. The eight- and six-question panels provide examples of differences and are too small for a stable product ranking. [Per-system and paired results](../../autoresearch/scale-261203/native/expanded-result.json) · [Store parity](../../autoresearch/scale-261203/native/expanded-parity.json)

### Combining native memory with original passages

We preserved whole native result lines up to 2 KiB and filled the rest of the 4 KiB packet with source turns ranked by character overlap and how much relevant information fits in the available bytes. Ranking saw the question and source text only. We tested this exact rule on both LoCoMo histories using one common reader and grader. The 48 native controls were re-answered under the first conversation’s rubric, which explains the difference from the second panel’s native scores above.

| Evidence policy | First conversation /150 | Second conversation /48 |
|---|---:|---:|
| GluoMem native | 60 | 12 |
| Cognee native | 79 | 17 |
| Character-ranked source passages | 94 | 26 |
| GluoMem native plus source passages | **103** | **26** |
| Mem0 native | **115** | **29** |

The combined policy gained 43 and 14 correct answers over native GluoMem. On the first conversation, it raised temporal answers from 5/34 to 21/34. It remained 12 answers behind Mem0 on that conversation and three behind on the second. Fusion versus native GluoMem had paired question-bootstrap 95% intervals of +21.3 to +36.0 points and +14.6 to +43.8 points, conditional on each fixed history. Fusion cost more reader tokens, about 201,000 versus 63,000 on the first history and 63,000 versus 39,000 on the second.

Every first-history packet used at least one turn from a session the older GluoMem writer had scrubbed. The benchmark re-created the original publicly released conversation and verified its source hashes. That result measures an alternative ingestion architecture that preserves sources. The second history’s source-first writer retained all 54 admitted pages covering 675 turns, making it the appropriate test for an embedded implementation. [Bridge experiment, costs, source parity and category breakdowns](../../autoresearch/scale-261203/bridge/README.md)

### The gain through the embedded SDK

`EmbeddedMemoryClient.recall_transcript_passages` accepts explicit source receipts, scope and a byte allowance. In one SQLite snapshot it verifies current source visibility, checks native excerpts against admitted source witnesses and fills the remaining space with character-ranked verified passages. The SDK uses general Unicode text processing. It supports source-only and mixed reads. Existing users can opt into it. [SDK](https://github.com/UkisAI-Egzakta/GluoMem/blob/4f210b825b80825454ff908bbfbe2328acae476c/gluomem/client/sdk.py) · [Passage retrieval](https://github.com/UkisAI-Egzakta/GluoMem/blob/4f210b825b80825454ff908bbfbe2328acae476c/gluomem/search/transcript_passages.py)

On the second conversation, the product path scored **24/48**, against **12/48** for the existing native path, **26/48** for the simulation, **17/48** for Cognee and **29/48** for Mem0. The gain over native GluoMem was +25.0 points, with a paired question-bootstrap 95% interval of +8.3 to +41.7. The product recovered 14/16 single-hop questions, 5/17 multi-hop, 5/11 temporal and 0/4 open-ended. Its five-question gap to Mem0 has a wide interval on this one history.

The product ran within 4 KiB and verified every returned line against the 54 admitted pages. Its combined packets averaged 92.5% overlap in distinct lines with the simulation. Seventeen were byte-identical and reused their exact settled reader/judge responses. The other 31 were freshly answered and graded. Only 11 combined packets actually fit evidence from both sources under the whole-line rule. Product retrieval p95 rose from **9.62 to 46.39 ms**. Its reader used **63,035 tokens** (1,313/question), versus **39,444** for native GluoMem and **22,885** for Mem0. Standalone reader plus judge cost was $0.007708 and incremental dispatch cost was $0.005614. This is an opt-in embedded feature measured on one source-first history. [SDK replay](../../autoresearch/scale-261203/product-bridge/result.json) · [Matched answer audit](../../autoresearch/scale-261203/product-bridge/answer-result.json)

## Spend, verification and next engineering work

The campaign recorded **11,827 completed model calls**, **8,604,306 input tokens** and **434,444 output tokens**. DeepSeek reader and grading receipts totaled **$1.138775**. The ledger accounted **$0.200314** for the 18 Terra calls at a conservative rate ceiling, giving **$1.339089** for the iteration. Eight DNS-failure reservations totaling **$0.064657** remain open without provider receipts. The original $50 budget has **$26.277639 available** after all campaign charges, outstanding reservations and the earlier allowance. These figures exclude local compute and storage. [Reconciled per-run ledger](../../autoresearch/scale-261203/accounting.json)

The next product experiment should optimize **which short, source-backed facts and passages reach the reader**. Mem0 answered five more questions on the embedded comparison with 64% fewer reader tokens. A concrete candidate is a small fact and event index that points back to original evidence, combined with a full exchange only when the short fact is insufficient. Optimize the evidence selection and packing code alongside the reader prompt. Use the seven-family objective, score wrong or stale action fields separately, and include actual lookup latency and both ingestion and reader costs. Freeze one candidate before testing on new conversations, personas and independently written workflows. The two LoCoMo histories and the current synthetic grammar now belong in the regression suite.

All 171 benchmark optimization tests and 41 targeted GluoMem SDK, transcript and evidence tests passed. The measured product changes are local to the workspace. The key preconditions for reproducing the offline budget search are the frozen corpora, paired answer artifacts and local ledger. From the benchmark checkout, the replay can write a separate output directory without modifying the original selection.

```powershell
.venv/Scripts/python.exe -m gluomem_bench.optimization.scale_joint_budget --output ../tmp/scale-261203-joint-replay
.venv/Scripts/python.exe autoresearch/scale-261203/transfer/paired_analysis.py
.venv/Scripts/python.exe autoresearch/scale-261203/accounting.py
```
