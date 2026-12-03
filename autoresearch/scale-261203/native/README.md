# Native comparators with 4 KiB of evidence

## Re-answering 150 matched LoCoMo questions

All three products had previously ingested the same 31-session conversation, `conv-47`. This run reused the exact ordered native evidence previously captured for each question. It reduced the old ceiling from 8,192 to 4,096 UTF-8 bytes, retaining a whole-line prefix with the original order and no repacking. It made no write or native retrieval calls. The same previously used reader prompt and blinded semantic judge ran on the pinned DeepSeek V4.1 Flash model with provider data collection denied. The judge received the original question, reference answer and current prediction.

| System | Prior correct at 8 KiB | Fresh read at 4 KiB | Packets changed | Reader input / output tokens | Reader p95 | Reader + judge USD |
|---|---:|---:|---:|---:|---:|---:|
| GluoMem | 62/150 | 60/150 | 0 | 59,735 / 3,127 | 1.91 s | $0.009948 |
| Mem0 | 118/150 | 115/150 | 0 | 87,115 / 3,226 | 1.61 s | $0.012120 |
| Cognee | 89/150 | 79/150 | 115 | 164,265 / 3,405 | 2.54 s | $0.020611 |

All 450 answers were scored. The 900 settled requests used 348,376 input tokens and 10,658 output tokens and cost **$0.042679**. Mem0 scored higher than Cognee on 41 questions and lower on five. Cognee scored higher than GluoMem on 41 and lower on 22. Mem0 scored higher than GluoMem on 59 and lower on four.

GluoMem and Mem0 lost a total of five net points with byte-identical evidence, establishing run-to-run answer or judge variation. Cognee changed verdict on 14 questions, including 13 whose packets were shortened. The archived 8 KiB answers were collected in an earlier run. Attribution of the full ten-question net decline to the byte ceiling would require interleaved reruns at both ceilings. All 150 questions share one conversation. [Results and paired tables](result.json) · [Frozen input identities and packet digests](freeze.json)

## Additional native lookups on the unified panel

The unified panel retained Mem0 and Cognee stores, but removed the temporary embedded GluoMem stores. The exact frozen pages can rebuild them locally with the pinned encoder and source-first writer, with zero hosted extraction requests. Each rebuilt or reopened system is compared against its original packets for the same history before use. The full stored GluoMem BEAM history found elsewhere has a different source scope. The unified panel already admitted 67 of its 238 source turns, and the expansion retains that same prefix.

The roster has 62 questions beyond the original unified matched pilot, including 48 LoCoMo, six BEAM and eight MemoryAgentBench. It shares zero questions with the separate retrieval confirmation. Another 48 MemoryAgentBench questions share the same released group label and have different source text, so they are outside the retained admission. The corresponding LongMemEval history has one original question and was already included in the earlier unified pilot. [Store inventory](store-inventory.json) · [Expansion roster](expanded-native-freeze.json)

GluoMem rebuilt all 297 previously admitted pages locally. The local acquisition reproduced **73/73** archived packet bytes, covering eight old questions per product on each of the three expanded histories and the original GluoMem LongMemEval packet. Mem0 and Cognee read copies of their retained stores. The first Cognee check stopped because the graph worker received the local model path in place of its original pinned tokenizer identifier. Restoring the original tokenizer and encoder configuration resolved the diagnostic without changing the worker gate. Only the byte-matched acquisition went to the reader. [Parity audit](expanded-parity.json) · [Frozen packet digests](expanded-packet-freeze.json)

| System | LoCoMo correct | BEAM mean utility | MemoryAgentBench correct | Reader input / output tokens | Native retrieval p95 | Reader p95 | Reader + judge USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| GluoMem | 14/48 | 43.3% | 3/8 | 52,419 / 3,289 | 8.0 ms | 2.54 s | $0.010214 |
| Mem0 | 32/48 | 43.3% | 6/8 | 25,613 / 3,606 | 32.9 ms | 2.06 s | $0.006605 |
| Cognee | 19/48 | 56.7% | 4/8 | 72,623 / 3,489 | 294.6 ms | 2.47 s | $0.012273 |

All 186 answers were graded with the unified pilot's reader and benchmark-native scoring paths. The 360 settled provider requests cost **$0.029092**, with no outstanding charges. The two experiments together cost **$0.071771** for hosted reads and judging. Native retrieval latency comes from the fresh local store lookups. The reread of the archived 150-question panel made no native lookups. [Expanded results and paired outcomes](expanded-result.json)

Counts are for exact released questions from three retained histories. The BEAM rubric is graded on six questions against the shared 67-turn admission. Multiple questions in a history share both source material and storage state, limiting generalization.

To reproduce offline packet checks and reports from the umbrella checkout:

```powershell
gluomem-bench/.venv/Scripts/python.exe -m gluomem_bench.optimization.scale_native_replay
gluomem-bench/.venv/Scripts/python.exe -m gluomem_bench.optimization.scale_native_inventory
gluomem-bench/.venv/Scripts/python.exe -m gluomem_bench.optimization.scale_native_expand local
gluomem-bench/.venv/Scripts/python.exe -m gluomem_bench.optimization.scale_native_expand report
```
