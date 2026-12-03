# What the memory packet contributed

The base and validation-selected configurations each had 440 complete pairs on the same 448 confirmation questions. Within each pair, the question, date, reader instructions, DeepSeek SKU and native grading protocol stayed fixed. The empty arm supplied an empty string in the memory field. The selected configuration uses the GEPA retrieval policy and the resolve reader.

| Benchmark | Base memory-on gain | Selected memory-on gain |
| --- | ---: | ---: |
| LoCoMo | +49.68 pp | +57.70 pp |
| BEAM | +31.92 pp | +39.14 pp |
| LongMemEval-S | +61.86 pp | +59.03 pp |
| MemoryAgentBench | +19.23 pp | +16.62 pp |
| Benchmark/task/group macro | **+40.67 pp** | **+43.12 pp** |

Memory improved 217 base pairs and worsened 14, with 209 ties. It improved 231 selected pairs and worsened 11, with 198 ties. Eight pairs per comparison had at least one missing native grade. Allowing those outcomes their most adverse or favorable values gives a gain range of +37.62 to +42.91 points for base and +40.32 to +45.26 points for selected. These are missing-outcome sensitivity bounds on this roster.

The two empty arms used 2,059 metered answer and grader requests and cost $0.153352 of the $1.50 combined cap. All reservations settled. The run reused the campaign's frozen questions.

See the [preregistration](preregistration.md), [paired results](results.json), and [usage receipt](usage.json).
