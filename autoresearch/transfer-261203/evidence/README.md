# Evidence coverage on public confirmation

The unexpanded 4 KiB turn index recovered more annotated source text than word BM25 on LoCoMo and BEAM. Character ranking with density packing recovered more than the turn index on BEAM and LongMemEval. These are retrieval comparisons. The word and character measurements did not generate new answers or grades.

| Dataset | Confirmation asks | Usable turn annotations | Any turn witness, turn / word / char-density | All annotated turns touched, turn / word / char-density | Mean annotated phrase recall, turn / word / char-density |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | 112 | 112 | 79 / 75 / 76 | 57 / 53 / 58 | 60.3% / 56.5% / 59.2% |
| BEAM | 112 | 100 | 56 / 52 / 76 | 27 / 25 / 51 | 36.4% / 34.5% / 58.2% |
| LongMemEval-S disjoint | 112 | 106 | 96 / 98 / 102 | 83 / 81 / 93 | 79.8% / 81.1% / 90.3% |
| MemoryAgentBench | 112 | 0 | — | — | — |

Each reconstructed turn packet matched the bytes and SHA-256 signature in the main confirmation plan. Word BM25 and character ranking with density packing saw the same source units and questions under the same 4 KiB budget, with their own frozen packing rules. The audit maps normalized five-word sequences from annotated turns to the packet. When a turn has fewer than five tokens, it uses its full three- or four-token sequence. A phrase must occur exactly once in the eligible history to count. “Touched” means at least one such phrase matched. Mean annotated phrase recall measures how much of this observable witness text appeared. Finding a phrase does not establish that the passage answers the question. [Per-case counts](cases.json) · [Audit code](audit.py)

LoCoMo supplies reference dialogue IDs, BEAM supplies mapped source-chat IDs, and LongMemEval supplies turn-level answer flags. All labeled turns for these cases were eligible. Six LongMemEval questions had session-only evidence labels, 12 BEAM questions lacked usable turn labels, and the MemoryAgentBench loader supplies no native turn labels. Those cases are excluded from turn-coverage denominators. The audit uses the frozen benchmark labels and their normal eligibility filters. [Dataset breakdown](summary.json)

## Answers by retrieved evidence

The main turn arm yielded 440 usable grades across 448 requests. BEAM had three incomplete reader results and two unjudged results. MemoryAgentBench had three incomplete reader results. Graded means exclude those eight cases and every denominator below counts graded cases. [Matched grades and status](joined.json)

| Dataset and native grade | No mapped witness | Some annotated turns touched | Every annotated turn touched | No turn-level measure |
| --- | ---: | ---: | ---: | ---: |
| LoCoMo, binary semantic accuracy | 24.2% (33) | 40.9% (22) | 96.5% (57) | — |
| BEAM, native rubric utility or normalized Kendall tau | 44.1% (40) | 46.4% (28) | 73.1% (27) | 83.3% (12) |
| LongMemEval-S disjoint, binary judge accuracy | 20.0% (10) | 23.1% (13) | 94.0% (83) | 100% (6) |
| MemoryAgentBench, category-specific exact match | — | — | — | 52.3% (109) |

LoCoMo and LongMemEval lost most of their misses where only some annotated turns were touched or none were found. Full turn coverage still left two LoCoMo and five LongMemEval misses. Requiring every annotated turn to be touched and at least 80% of the unique witness phrases to appear left those same seven misses. Within this stronger subset, 18 LoCoMo and 22 LongMemEval packets also contained the same multiword reference phrase found verbatim in an annotated turn after normalization. One of those LongMemEval answers received zero. Its reference words were present in the packet, so a simple absence of those words cannot account for the zero. The grade archive contains answer hashes, so it cannot isolate the reader's interpretation from the grader's judgment.

BEAM had 25 graded cases above the stronger coverage threshold. Ten scored below full credit, including three zeroes. Thirteen of 40 scored cases with no matched witness still earned full credit. The mapped chat IDs can identify relevant turns, and the native rubric or ordering metric can reward an answer based on unannotated evidence or partial inference. These cases support checking evidence and reading separately. MemoryAgentBench has usable answer grades without turn labels, so the audit cannot attribute its losses to lookup or reading. [Stratified grades and high-coverage checks](summary.json)
