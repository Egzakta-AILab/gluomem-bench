# Conversational retrieval pilot

The two local arms replay the exact 25-question public native corpus under the same ingestion and 4,096 UTF-8 byte packet limits. The native incumbent packets come from the existing GluoMem source-first writer and hybrid search. The local index sees the original authorized write pages. It joins page fragments in ingestion order, reconstructs dated turns with speaker prefixes, and indexes ordinary lines in undated sources. It splits long units at up to 1,000 UTF-8 bytes. The local policies use one rule across the four families.

Both arms rank units using BM25 and pack the selected units in ingestion order. The expanded arm adjusts ranking for directly named speakers and explicit dates and looks at up to two adjacent units around eight anchors, within the same date. Temporal wording and named speakers affect those additions. The unexpanded arm uses the same units, ranker, packer, and budget. The ranker processes a query against an index already built from the eligible writes. Serving consumes no source annotations, family labels, grading outputs, or hosted calls.

## Offline checks

| Arm | Packets | Median bytes | Median retrieval ms | p95 retrieval ms | Eligible support chunks found | Cases with every eligible chunk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expanded | 25 | 4,059 | 0.121 | 0.482 | 11 / 23 | 3 / 13 |
| Unexpanded | 25 | 4,065 | 0.074 | 0.320 | 11 / 23 | 4 / 13 |
| Native GluoMem | 25 | 3,448 | 10.354 | 12.418 | 4 / 23 | 2 / 13 |

The support diagnostic looks for each contiguous normalized token sequence in the packet. The 23 support chunks come from 13 questions with complete annotated support in the authorized source. Long annotations are split with the same parser used by the index. This lexical diagnostic can miss equivalent evidence expressed with a different date or speaker prefix. Retrieval timings exclude the reader and the local build, which took 2–12 ms per history. Native timings are historical. Expansion changed 14 packets, including eight LoCoMo, five BEAM and one LongMemEval-S packet.

## Shared reader results

| Arm | Equal-family utility | Pooled utility | LoCoMo | BEAM | LongMemEval-S | MemoryAgentBench |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native GluoMem repeat | 47.92% | 33.33% | 12.50% | 54.17% | 100% | 25.00% |
| Expanded | 72.33% | 64.59% | 75.00% | 64.34% | 100% | 50.00% |
| Unexpanded | 75.42% | 68.53% | 75.00% | 76.67% | 100% | 50.00% |

All 25 questions received a grade in each arm. The native repeat matched every historical native grade. Against the repeat, the unexpanded arm improved nine requests, tied 15 and lost one. The expanded arm improved eight, tied 16 and lost one. Expansion itself improved one BEAM question from 13.33% to 14.71% and reduced another from 100% to 0%. The other 23 grades tied. Previous matched-roster equal-family utility was 64.10% for Mem0 and 69.52% for Cognee. This is a regression panel of previously used histories.

| Arm | Reader input/output tokens | Reader cost | Grader input/output tokens | Grader cost |
| --- | ---: | ---: | ---: | ---: |
| Native GluoMem repeat | 25,258 / 1,435 | $0.003128 | 21,591 / 1,856 | $0.003463 |
| Expanded | 26,503 / 1,567 | $0.003738 | 23,141 / 1,931 | $0.004088 |
| Unexpanded | 26,273 / 1,266 | $0.003712 | 21,708 / 1,838 | $0.003742 |

The table attributes a standalone cost to each arm. Eleven exact duplicate case-and-packet inputs reused the reader and grader receipts. The pilot settled $0.019816 across 64 reader calls and 174 grader calls, with zero pending spend. Three pre-dispatch DNS failures had zero charge. Each actual dispatch used the pinned DeepSeek route with collection denied. Median reader time was 806 ms for native, 1,004 ms for expanded and 1,019 ms for unexpanded. The individual timings include provider variation.

[Live results and per-question receipts](live/results.json)

## Reproduce

From the benchmark directory, run:

```powershell
.venv/Scripts/python.exe -m gluomem_bench.optimization.conversation_transfer generate
.venv/Scripts/python.exe -m gluomem_bench.optimization.conversation_transfer diagnose
.venv/Scripts/python.exe -m gluomem_bench.optimization.conversation_live report
.venv/Scripts/python.exe -m pytest -q tests/optimization/test_conversation_transfer.py
```

The `generate` command rebuilds the source-bearing `expanded/packets.jsonl` and `unexpanded/packets.jsonl` locally. [Policy freeze](freeze.json) · [Offline diagnostics](diagnostics.json) · [Source build timings](builds.json) · [Live pilot freeze](live/freeze.json)
