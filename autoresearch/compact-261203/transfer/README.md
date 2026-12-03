# Cross-corpus evidence composition

The candidate and its matched control share character retrieval and a 2 KiB evidence budget. The candidate scores literal source sentences using their parent-turn score and query-term coverage. It retains available date/speaker prefixes, preserves source order, removes repeated rendered excerpts, and can add one adjacent sentence from the same original turn. Longer sentences are split only at word boundaries. The control keeps complete dated turns using the original fixed character-density ordering. A 4 KiB character arm reuses the earlier reader and grade only when its full original request and settled payload receipt match. [Composition implementation](../../../gluomem_bench/optimization/compact_transfer.py) · [Frozen live plan](dispatch.json)

This is an offline composition trial over existing public memory turns. It does not exercise the production SDK's persisted fact-recall path. The provider receives only the approved questions, selected excerpts under the byte cap, and the original grading envelopes. It uses pinned DeepSeek V4.1 Flash with data collection denied and performs no new ingestion. [Live implementation](../../../gluomem_bench/optimization/compact_transfer_live.py)

## Development selection

GEPA, AdaEvolve and budget-matched random each scored 16 settings per seed on 205 annotated discovery questions. Group-disjoint validation scored six discovery winners on 124 annotated questions. The discovery, validation and live rosters used 80, 37 and 58 distinct corpus-local groups respectively, with zero overlap. The proxy equally weights family and task after combining answer-term coverage and annotated source-term coverage. It excludes unannotated and abstention cases. [Design](design.json) · [Validation freeze](freeze.json)

| Search method | Best validation proxy over two seed winners |
|---|---:|
| Fixed 2 KiB character density | **59.58%** |
| AdaEvolve | 55.06% |
| GEPA | 52.60% |
| Random | 52.60% |

The best composition used 25% parent-turn weight, no byte-density penalty, at most three anchors per turn and one adjacent same-turn sentence when it fit. Discovery compared this expansion mechanism with no expansion and a linked-only version. All six shortlisted compositions trailed the fixed control on validation. We froze the top composition for an answer-level comparison because lexical annotation coverage and native answer quality can disagree. [AdaEvolve trace](ada-42.json) · [GEPA trace](gepa-42.json) · [Random trace](random-42.json)

Keeping the winning policy's other settings fixed, validation coverage was 34.59% with no expansion, 35.16% with the linked-only expansion, and 55.06% when it could take one adjacent sentence based on fit alone. This development ablation isolates expansion and does not alter the live selection. [Expansion ablation](expansion-ablation.json)

## Native answer confirmation

The 192 repeated confirmation requests include 48 from each of four public corpora. The equal-family utility averages native task and history scores and counts missing grades as zero. The evidence proxy is measured on 169 annotated requests. Provider p95 covers reader calls. Local p95 covers batched ranking and packing and excludes shared index construction. [Native results](summary.json)

| Policy | Native utility | Evidence proxy | Mean evidence bytes | Reader tokens | Standalone reader USD | Reader p95 | Local p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sentence composition, 2 KiB | 55.22% | 55.02% | 2,040 | 141,829 | $0.019979 | 2.58 s | 101.5 ms |
| Fixed character density, 2 KiB | 56.10% | 55.60% | 1,942 | 132,426 | $0.017648 | 3.44 s | 97.4 ms |
| Archived fixed character density, 4 KiB | **64.35%** | **66.93%** | 4,027 | 237,231 | $0.035138 | 4.68 s | — |

Against equal-budget character density, composition gained 23 cases and lost 21. The paired macro difference was −0.88 pp, with a 95% history-weighted interval from −5.29 to +3.59 pp. Composition used 7.10% more reader tokens. It gained 6.48 pp on LongMemEval and 6.25 pp on MemoryAgentBench and lost 10.23 pp on LoCoMo and 6.03 pp on BEAM. The largest negative slices were LoCoMo single-hop (−50.00 pp on 13) and BEAM knowledge update (−41.67 pp on five). Those slices are small. Missing grades were zero for composition and one for equal-budget character retrieval. [Case scores and proxies](scores.json)

The same-budget answer and proxy scores sometimes disagreed. Composition won a native answer despite lower lexical coverage on nine cases and lost despite higher coverage on one. On the 46 questions from histories absent before the original hosted archive, it gained 6.52 pp in question-mean utility versus 2 KiB character retrieval. That set is mostly LongMemEval. Against the original 4 KiB control, composition saved 40.21% of reader tokens and lost 9.12 pp in equal-family utility. The measured gains are family-specific and do not support promoting this composition as a general replacement. [Paired comparisons](summary.json)

The experiment used 384 newly generated answers and 691 native judge calls, settling **$0.085394** with no pending holds. It reused all 192 old 4 KiB reader and grading outcomes by exact reader payload. The first report export failed on an in-memory NumPy scalar after all reader and judge rows had settled. Local replay from the terminal JSONL normalized those values and produced the complete report without another provider call. The audit rebuilt all 384 new reader inputs and matched their settled receipt hashes. [Metered usage](usage.json) · [Receipt audit](receipt-audit.json)
