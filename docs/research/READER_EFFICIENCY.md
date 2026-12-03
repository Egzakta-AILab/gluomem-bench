# Memory reader quality, tokens and cost

3 December 2026. We measured two ways to make a memory answer cheaper. One gives the model fewer source passages. The other puts the same verified passages in a more compact format. The first can remove a fact needed to answer. The second can change how the reader interprets a fact even when software can reconstruct the original input exactly. We tested both with DeepSeek via OpenRouter.

## Fewer passages across four public benchmarks

The four-source panel repeats the previously frozen 48 training and 64 development questions. Each split includes LoCoMo, the group-disjoint adapted LongMemEval-S, BEAM and MemoryAgentBench. Six configurations competed in training. We froze two finalists under a training token and cost rule before executing development. The development comparison also includes three fixed controls. Each request uses the same model, maximum 768 output tokens, per-task grader and chronological source visibility. Reader costs exclude grading. A KB in the table is 1,024 bytes of evidence. The byte limit excludes the question, system instructions and API formatting. Model token counts come from provider receipts.

| Development configuration | Balanced score / 100 | BEAM | LoCoMo | LongMemEval | MemoryAgentBench | Input / output tokens | Reader cost | Answer p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original reader, 4 KB | 48.71 | 48.40 | 56.25 | 71.43 | 18.75 | 71,597 / 5,334 | $0.009611 | 2.92 s |
| Previous manual candidate, 4 KB | 47.43 | 45.68 | 56.25 | 69.05 | 18.75 | 74,327 / 7,488 | $0.011079 | 5.03 s |
| Original reader, 2 KB | 49.56 | 56.59 | 56.25 | 66.67 | 18.75 | 37,732 / 4,966 | $0.007974 | 3.20 s |
| Concise prompt, 2 KB | 46.75 | 51.59 | 56.25 | 66.67 | 12.50 | 39,845 / 2,200 | $0.006351 | 1.64 s |
| Concise prompt, 3 KB with excerpts of oversized turns | 43.99 | 41.43 | 56.25 | 59.52 | 18.75 | 58,049 / 2,432 | $0.008071 | 1.39 s |

The 2 KB original prompt cleared the first development rule: quality above both controls, each dataset within five points of the original reader, at least 10% fewer reader tokens and a lower reader bill. Relative to the original reader it saved 47.3% of input tokens and 44.5% of total reader tokens. It won four questions, lost seven and tied 53. Larger wins in several equally weighted BEAM tasks explain how the balanced score can rise with more losses than wins. Gains included BEAM updates, instruction following and temporal reasoning. Losses included LoCoMo multi-hop, a LongMemEval preference, BEAM contradictions, multi-session reasoning and two ordering questions. All 64 cases were graded in all five arms. On the old and fresh 4 KB controls, identical packets yielded different answer hashes on 41/64 original-prompt cases and 46/64 manual-prompt cases. The initial +0.86-point gain is smaller than the 1.46-point repeat swing of the original reader. [Paired grades, all changes and receipts](../../autoresearch/efficient-reader-261203/report.json) · [Frozen training selection](../../autoresearch/efficient-reader-261203/frozen.json)

The additional adaptive budget experiment used query-term coverage in the cheaper packet to decide whether a request should get more evidence. It could see the query and its retrieved packet at serving time. We fixed the statistic, thresholds and rejection rules before reading development grades. The two thresholds that routed to both candidates reduced training quality relative to always using the cheaper finalist. That finalist also missed the BEAM quality floor. The policy therefore retained the original reader and saved zero tokens. Its comparison reuses measured case-level calls. [Training, held-out replay and decision](../../autoresearch/adaptive-budget-261203/report.md)

### Does the 2 KB result repeat?

We froze the original prompt and both budgets and reran them twice, interleaving the arms within each block. This adds independent model responses to the same 64 questions. It does not add independent people or histories.

| Paired block | 4 KB score | 2 KB score | Change | LongMemEval change | 4 KB / 2 KB reader bill | 4 KB / 2 KB answer p95 |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 48.71 | 49.56 | +0.86 | −4.76 | $0.009611 / $0.007974 | 2.92 / 3.20 s |
| Confirmation 1 | 50.06 | 51.45 | +1.39 | −4.76 | $0.011766 / $0.006602 | 4.06 / 3.73 s |
| Confirmation 2 | 46.37 | 48.11 | +1.74 | −9.52 | $0.010184 / $0.006600 | 4.35 / 3.68 s |

Over all three blocks the balanced scores averaged 48.38 and 49.71. At 2 KB the 192 repeated reader requests consumed 113,201 input and 14,405 output tokens, versus 214,792 and 16,139 at 4 KB. Total reader tokens fell 44.7%, input tokens fell 47.3%, and reader charges fell 32.9% ($0.031561 to $0.021176). Latency varied by block. The aggregate quality gain repeated, but LongMemEval regressed each time and exceeded the five-point loss limit in the last block. MemoryAgentBench tied throughout. One 2 KB BEAM preference outcome in the final block was unjudged and counted as zero in the scheduled outcome. With grader gaps excluded, 63 cases were comparable in that block. Keep 2 KB as an opt-in research candidate pending transfer to new histories. [Both confirmation blocks, per-task scores and resources](../../autoresearch/efficient-reader-261203-confirmation-finish/result.json)

## Compact verified evidence through the GluoMem SDK

We implemented `render_source_context` for applications that already request verified sources. It writes field names once and preserves the order and content of verified quotes, speaker identities, revisions, and observation and event dates. It can reconstruct the standard rendering byte for byte. Empty, single-item and byte-incompressible contexts use the ordinary format. A caller can use the compact representation at the same retrieval depth, or separately try fewer hits. [API and usage](https://github.com/UkisAI-Egzakta/GluoMem/blob/4f210b825b80825454ff908bbfbe2328acae476c/docs/structured-extraction.md#reading-sources-and-handling-changes)

Six invented histories were ingested chronologically through the embedded SQLite SDK with mock embeddings and the local writer fallback. Each supplied an original fact, an updated source revision and a retraction. We asked DeepSeek the same natural-language question at each checkpoint, requested a short answer and graded normalized exact match locally. After retraction only explicit abstention earned credit. Every arm correctly answered all six original, six revised and six withdrawn cases. Independent checks covered scope, time window, stale witnesses, explicit correction with retained history and an unaffected second witness. These scripted histories exercise quote lookup. They supply limited evidence on broader conversation, temporal synthesis or downstream tool execution.

| Source rendering / retrieval limit | Correct | Actual input / output tokens | Billed reader cost | Provider p95 |
|---|---:|---:|---:|---:|
| Standard / 10 hits | 18/18 | 13,787 / 49 | $0.001216 | 2.23 s |
| Compact / 10 hits | 18/18 | 11,292 / 49 | $0.001375 | 1.03 s |
| Standard / 8 hits | 18/18 | 12,344 / 49 | $0.001261 | 1.52 s |
| Compact / 8 hits | 18/18 | 10,190 / 50 | $0.000995 | 1.80 s |

At fixed depth, compact rendering reduced billed input tokens 18.1% and the actual bill rose 13.1%. The combined compact/8 configuration reduced input tokens 26.1% and the bill 18.2% against standard/10. Cache credits and effective routing prices can vary across calls; these sub-cent differences should be repeated on real traffic. Using the byte-based product estimator alone would have predicted 27.5% fewer tokens for compact/10. The provider's 18.1% saving includes the full reader request and uses its actual tokenizer. In the offline depth stress test, three hits recovered only 2/12 original and revised source passages, and one hit recovered none. A source revision could also leave older frame text in an SDK response while the witness layer correctly excluded the old quote. Use the verified sources for this path and explicit frame correction when a fact is superseded. [Live product receipts](../../autoresearch/scoped-source-format-261203-v2/result.json) · [Exact reconstruction](COMPACT_PRODUCT_SOURCE_CONTEXT.md) · [Scope and lifecycle checks](SCOPED_PRODUCT_RECALL.md)

## Cost, verification and adoption

The iteration used 2,282 DeepSeek requests, 1,435,796 input tokens and 110,088 output tokens including grading. All provider receipts totaled $0.230980. The remaining spendable amount under the original $50 limit was $36.883935 after the prior allowance and outstanding older reservations. There are no outstanding holds from these experiments. Three settled requests from the initial product launch are included. Concurrent per-request reservations exceeded its $1 sublimit; the run was repeated at lower concurrency with the first $0.000198 deducted. The first confirmation block also completed all inference before a numeric type check interrupted reporting. We corrected native-scalar handling and replayed the complete first-block receipts before issuing only the missing second block. [Search ledger](../../autoresearch/efficient-reader-261203/usage.json) · [First confirmation](../../autoresearch/efficient-reader-261203-confirmation/usage.json) · [Final confirmation and campaign balance](../../autoresearch/efficient-reader-261203-confirmation-finish/usage.json) · [Product run](../../autoresearch/scoped-source-format-261203-v2/usage.json) · [Initial product launch](../../autoresearch/scoped-source-format-261203/usage.json)

The compact renderer is available to product callers as an opt-in. The tests cover exact reconstruction and unchanged scoped recall, sync/async HTTP and embedded SDK behavior. The optimization suite passed 86 tests; the SDK and renderer suite passed 16. On a larger evaluation, keep retrieval depth fixed for the first compact-format comparison, include preference and multi-hop failures on fresh histories, and measure billed tokens and actual charges separately. Any later reduction in retrieval depth needs its own quality evidence.
