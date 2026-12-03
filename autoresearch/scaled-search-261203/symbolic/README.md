# Symbolic formula transfer

Each search evaluated 32 coefficient vectors against the same 952 training questions. The word-only formula seed scored 0.4411 on the preregistered training objective. GEPA reached 0.4649, AdaEvolve reached 0.4610, and random search reached 0.4605. All three nominees were frozen before reading validation support.

The transfer panel supplied 89 answerable questions with turn support in 33 source groups. LoCoMo contributed 31 questions from one group, BEAM contributed 28 from two groups, and LongMemEval-S contributed 30 from 30 groups. The readout weights groups equally within each family and then weights the three families equally.

| Policy | All support at 20 | Complete 4 KiB packet | Recall in 4 KiB packet |
| --- | ---: | ---: | ---: |
| Word BM25 | 54.69% | 50.21% | 62.02% |
| Frozen manual control | 52.50% | 47.89% | 61.06% |
| Frozen random nominee | 59.10% | 58.19% | 68.52% |
| Frozen GEPA nominee | 50.28% | 56.18% | 69.76% |
| Frozen AdaEvolve nominee | 54.48% | 53.79% | 66.82% |
| Symbolic GEPA | 59.10% | 49.87% | 59.48% |
| Symbolic AdaEvolve | 56.88% | 47.78% | 59.96% |
| Symbolic random | 56.88% | 48.76% | 58.92% |

None of the symbolic nominees improved complete packed evidence over word BM25 or the best frozen control. Symbolic GEPA tied the best all-support-at-20 score and improved LongMemEval-S packed completeness from 56.7% to 66.7% against BM25. Its completeness dropped from 35.9% to 24.9% on BEAM and tied BM25 on LoCoMo. Symbolic AdaEvolve raised LoCoMo packed completeness from 58.1% to 61.3%, with a larger BEAM decline from 35.9% to 22.1%. Each method searched one seed, and there were few independent LoCoMo and BEAM validation histories.

Loading took 5.34 seconds, training index construction 17.37 seconds, search 2.41 seconds for GEPA, 2.52 seconds for AdaEvolve and 1.94 seconds for random, and validation indexing and scoring 2.37 seconds. The experiment made no hosted calls and accessed no reader grades or confirmation annotations for its metrics.

See [preregistration](preregistration.md), [frozen coefficients and provenance](frozen-formulas.json), and [validation transfer receipt](transfer.json). To reproduce, run `probe.py` in the benchmark environment with one `--data-dir` per pinned corpus root and `--sky-python` pointing to the existing isolated SkyDiscover Python 3.13 runtime. To apply a frozen coefficient vector, construct `SymbolicFormula` and call `FormulaIndex(cases).retrieve(case, formula)` from `gluomem_bench.optimization.scaled_symbolic`.
