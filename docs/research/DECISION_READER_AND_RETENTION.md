# Choosing a reader for actions and remembering confirmed preferences

Use the short reader for everyday questions. For a tool the application has already selected, GluoMem now provides an optional single-call action prompt. It reduces several kinds of wrong argument at the cost of more tokens and more abstentions. For long-lived preferences, the source-first writer now honors an explicit, separately sourced confirmation even when the original message already exists.

## A tool-specific reader

GEPA with Terra reflection, SkyDiscover AdaEvolve, and matched random search each evaluated five policies on 24 training requests across ten older histories. The policies varied how to resolve scope, time and authority, and how to present the evidence. GEPA's best score belonged to the original reader. AdaEvolve and random independently chose the same instructions and the same list-of-lines format. Every finalist then saw identical source-first hybrid evidence and the same DeepSeek V4.1 Flash model. Candidates were frozen before the answers on 12 new histories were evaluated. [Search, frozen policies, and receipts](../../autoresearch/decision-reader-261203/results.md)

| Reader | Fresh tool actions / 71 | Forbidden outputs on 84 requests | False abstentions on 84 | Total reader tokens | Reader USD | Lookup + reader p95 |
|---|---:|---:|---:|---:|---:|---:|
| Original short reader | 59 | 4 | 2 | 29,801 | 0.003924 | 1.26 s |
| Manually written | 63 | 2 | 3 | 36,769 | 0.004858 | 1.21 s |
| GEPA changed nominee | 60 | 2 | 4 | 37,375 | 0.005194 | 1.39 s |
| AdaEvolve / random nominee | 61 | 2 | 5 | 36,338 | 0.005310 | 1.31 s |

The other 13 requests were ordinary questions. Every arm returned the expected phrase in all 13. Strict whole-answer matching awarded only four or five successes because answers included punctuation or additional words. The manually written prompt had the highest fresh action count. On the older 54-action regression it introduced two new forbidden answers. The AdaEvolve policy introduced none on either panel. On those earlier actions it reduced unsupported fills from four to zero and forbidden outputs from four to one, and increased false abstentions from one to five. Fresh paired uncertainty for the AdaEvolve change on all 84 requests spans −2.38 to +7.14 percentage points by history resampling. [Fresh results](../../autoresearch/decision-reader-261203/fresh-summary.json) · [Regression results](../../autoresearch/decision-reader-261203/regression-summary.json)

The implemented helper uses the AdaEvolve policy for known tool arguments. Rebuilding the actual payload from the product reproduced the paid request hash for all 71 fresh actions and all 54 regression actions. Serving ordinary requests with the original reader is a deployment choice made after observing transfer. Reconstructing that combination from the paid responses yields 61/71 fresh tool actions, 35,308 total tokens over all 84 requests, $0.005033, and 1.30 s p95. No model selects the route. The application already knows whether it is preparing a tool call. The helper builds messages locally and leaves schema validation and execution with the caller. [Product contract verification](../../autoresearch/decision-reader-261203/product-verification.json)

## Four public benchmarks

The public transfer used 128 previously authorized questions, 32 per family, drawn by task and source group from the older 448-question confirmation roster. They were outside the action optimizers' training. We preserved each native output format, verified the 4 KiB evidence packet hash against the earlier run, and reran the short reader. Here the intervention was solely the portable decision instructions. We kept the evidence representation and retrieval fixed. [Protocol](../../autoresearch/decision-transfer-261203/protocol.md)

| Native utility, percent | Short reader | Manual instructions | AdaEvolve instructions |
|---|---:|---:|---:|
| BEAM | 51.2 | 52.4 | 47.7 |
| LoCoMo | 59.4 | 53.1 | 59.4 |
| LongMemEval | 81.4 | 70.7 | 67.1 |
| MemoryAgentBench | 44.0 | 36.9 | 36.9 |
| **History, task, and benchmark macro** | **59.0** | **53.3** | **52.8** |
| Reader tokens across 128 | 158,016 | 164,668 | 165,103 |
| Standalone reader USD | 0.023771 | 0.023304 | 0.021954 |
| Provider answer p95 | 3.63 s | 4.03 s | 3.30 s |

Each arm had two missing MemoryAgentBench grades, scored zero. On 126 jointly scorable questions, the portable AdaEvolve instructions improved six and worsened sixteen relative to the short baseline. Even assigning the missing outcomes their most favorable possible scores leaves a negative macro difference. Baseline repeatability also matters. The same short reader scored 57.4% in the earlier run on this subset, versus 59.0% in the rerun. Only 43/128 answer strings were identical. This panel includes two LoCoMo, four BEAM, four MemoryAgentBench, and 32 LongMemEval source groups. [Native scores, missing-grade bounds, and costs](../../autoresearch/decision-transfer-261203/results.json)

## Two proposed mechanisms

Deleting only the sentence “Use the exact stored value when known” fixed two of the four previously failed one-off overrides on the fresh panel. Two other requests regressed, leaving the overall count at 63/84. The earlier 54-action panel improved by one, although two cases acquired a new harmful output. This is evidence for one contributing cause of override errors. A second local lookup triggered on empty or multi-field requests routed 33/84 cases, added zero distinct eligible evidence under the shared byte limit, and doubled lookup p95 from 8.70 ms to 18.42 ms. An equivalent second query cannot repair missing evidence when it returns the same passages. [Sentence and lookup ablations](../../autoresearch/decision-reader-261203/ablation/summary.json)

## Long-term preferences

Previously a user could confirm “keep this preference” and an exact duplicate could exit semantic consolidation before GluoMem recorded the pin. The source-first path now routes a typed, explicit pin through the normal write gate and tracks the fallback lifetime. A separate confirmation can retain only the durable excerpt of a longer turn. Withdrawing the last pin source restores the surviving evidence's retention policy. Independently pinned or independently durable evidence keeps its authority. Older shared pins can lack the marker needed to distinguish their original authority.

The offline SQLite test advanced both the eligibility clock and the expiry sweep. With the same user confirmations, the previous pin path returned one of five confirmed preferences at day 91. The revised path returned all five. At day 180 it returned all three still authorized after a forget and a source retraction. The one-off detail, unconfirmed preference, and other tenant's records never appeared at the later checks. This was a controlled lifecycle test with mock embeddings. The application supplies explicit user confirmation; automatic inference of standing intent remains unmeasured. [Retention evidence and reproduction](../../autoresearch/retention-261203/README.md)

## Verification and accounting

259 product checks covering the writer, lifecycle, SDK, reader, storage, frames, search, and context passed, along with 129 benchmark optimization tests. The five ledger runs accounted for $0.241404 including conservative Terra accounting. Two initial network attempts retain $0.629454 in reservations. $30.881106 remains available under the $50 campaign ceiling after all prior charges and reservations. The experiments used local stores and made no external tool actions.
