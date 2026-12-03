# Joint offline evidence retrieval

This experiment applies one retrieval program to every query. It trains jointly on positive turn-level annotations from LoCoMo, BEAM 128K, and a controlled LongMemEval-S view with disjoint source groups. The search and frozen development comparison make zero hosted calls. The original LongMemEval-S and Oracle comparisons are diagnostic because they share source material with the controlled view. MemoryAgentBench contributes to the broader answer evaluation but has no annotated source turns for this objective.

Each program packs whole UTF-8 source turns plus one newline byte per turn under the same 2,048-byte limit. The simple control ranks turns with BM25. The other fixed controls rank radius-one windows or combine the turn and window ranks with reciprocal rank fusion. The optimizer candidate can change the ranking operation, window radius, neighboring evidence expansion, and packing rule. The query path receives the question and eligible source turns. The evaluator checks benchmark evidence only after packing.

The objective averages annotated-turn recall and the fraction of questions with all annotated turns packed. It weights each source group equally within a dataset/task stratum, then averages the strata. The 231 positive training questions and 190 positive development questions cover the same 20 strata. Development uses a fixed public grouped split for this experiment. Some histories have appeared in previous local runs. The retained sealed split was skipped.

| Control or training-selected program | Training | Grouped development | Native LongMemEval diagnostic |
| --- | ---: | ---: | ---: |
| Turn BM25 | .4276 | .4893 | .7350 |
| Window BM25 | .4242 | .4186 | .5826 |
| Radius-one reciprocal rank fusion | .4486 | .5019 | .7112 |
| Random sweep winner | .4783 | .5296 | .7953 |
| GEPA winner | .4965 | .5143 | .7594 |
| AdaEvolve winner | .4965 | .5143 | .7594 |

Both optimizers chose fusion with a radius of two, rank packing and no neighbor expansion. The sweep chose turn BM25 with density packing. The sweep improved the development aggregate by 4.0 points over the turn control. The optimizer winners improved by 2.5 points, including a 7.3-point LoCoMo improvement. Controlled LongMemEval-S decreased by 0.1 points with the optimizer winners and by 0.5 points for LoCoMo with the sweep. Every compared program returned some evidence on every scored question. [Per-task scores, candidate receipts, and data inventory](multitask-retrieval-results.json)

The offline run compares eight proposals from each method at seed 42. GEPA uses Pareto-based parent selection over the training strata and admitted three proposals to its archive. AdaEvolve uses its island database and evaluated all eight proposals. Their proposals use the same local metric-guided mutation. The live joint instruction and program driver separately accepts a model teacher and meters calls through its caller.

## Leave one benchmark family out

Each fold excludes an entire benchmark family from training, searches all 20 programs on the other two families, then evaluates the chosen program on the omitted family's grouped development questions. Equal training scores use fixed library order. The LongMemEval fold excludes all LongMemEval variants. Its grouped development target is the controlled LongMemEval-S view. The two native LongMemEval views remain diagnostics throughout. The split and byte budget match the joint search.

| Omitted family | Program chosen on the other families | Development questions / strata | Turn BM25 | Selected | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| BEAM 128K | Radius-two fusion, rank packing | 72 / 9 | .34288 | .36701 | +2.41 pp |
| LoCoMo | Turn BM25, density packing | 48 / 4 | .42188 | .41667 | −0.52 pp |
| LongMemEval | Radius-two fusion, rank packing | 70 / 7 | .71615 | .71480 | −0.14 pp |

The family macro rose from .49363 to .49949 and the task-stratum macro rose from .48932 to .49867. BEAM accounts for the gain. LoCoMo's development rows share one history, which limits what its fold can establish about generalization. LongMemEval supplies native turn flags on some questions in its abstention category. The evidence metric checks coverage of those flagged turns and leaves the answer decision to the reader evaluation. [Leave-one-benchmark-out receipt](multitask-retrieval-leave-one-out.json)

## Reproduce

Run from the benchmark checkout. Supply each directory containing a pinned local source with a repeated `--data-dir` argument. The complete inventory records the filenames and hashes. Use the isolated Python 3.13 executable for the pinned SkyDiscover distribution. It receives candidate programs and aggregate training scores over standard I/O.

```powershell
$sourceArgs = @('--data-dir', '<LoCoMo data>', '--data-dir', '<LongMemEval data>',
                '--data-dir', '<BEAM data>', '--data-dir', '<MemoryAgentBench archive root>')
$python = '.venv/Scripts/python.exe'
$adaPython = '<SkyDiscover venv>/Scripts/python.exe'
$module = 'gluomem_bench.optimization.multitask_search'

& $python -m $module sweep @sourceArgs --train-only --output sweep-selection.json
& $python -m $module gepa @sourceArgs --train-only --output gepa-selection.json
& $python -m $module adaevolve @sourceArgs --train-only --adaevolve-python $adaPython --output ada-selection.json
& $python -m $module evaluate-frozen @sourceArgs --selection sweep-selection.json --selection gepa-selection.json --selection ada-selection.json --output frozen-comparison.json
& $python -m $module leave-one-benchmark-out @sourceArgs --output leave-one-benchmark-out.json
```

The frozen comparison evaluates the fixed controls and picks from the three training receipts on grouped development and diagnostic data. Its inputs use the same sample, fixed cap, attempts, seed and training baseline. The leave-one-benchmark-out command builds new fold-specific selections and compares them with the turn baseline on each omitted benchmark's grouped development rows.
