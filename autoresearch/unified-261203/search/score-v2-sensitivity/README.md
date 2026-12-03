# Mixed search scoring sensitivity

The baseline decision is unchanged after applying the two provable schema-key corrections. Neither challenger passed the validation cost cap or the confirmation abstention floor. This is a retrospective sensitivity using the original public grades and saved synthetic action metrics.

| Confirmation utility | Baseline V1 → sensitivity | Always char-density V1 → sensitivity | 2 KiB char-density V1 → sensitivity |
|---|---:|---:|---:|
| Five-family macro | 62.13% → 62.46% | 64.66% → 64.99% | 65.07% → 65.40% |
| Robust utility | 57.44% → 57.71% | 60.14% → 60.41% | 60.47% → 60.73% |
| Synthetic everyday | 84.22% → 85.89% | 82.17% → 83.83% | 84.22% → 85.89% |

Both corrections are for heron-beads-05 in the confirmation panel. The word and character retrievers each produced a receipt with a valid schema and every declared value correct, which proves that the single decoded value was null. V1 searched the serialized response and matched the forbidden word “round” in the required field name. V2 checks only decoded string values, so both exact-schema responses pass.

The mixed-search acquisition saved grades and packet fingerprints. It did not retain raw model responses. For 46 additional scored receipts with forbidden phrases and imperfect slot/schema results, the value-level stale diagnostic cannot be recovered from the saved aggregates. Their original metrics were carried through. There were no provable corrections on train or validation, and the repeated matched GEPA, AdaEvolve, and random searches returned the same nominees in the recorded rerun. AdaEvolve can vary its proposal path with the same reported seed. The paired confirmation therefore uses the exact original frozen nominees. This sensitivity leaves the original V1 comparison intact and made no hosted calls.

Run from the benchmark repository using the original action grade receipts and shared metering ledger.

~~~powershell
.venv/Scripts/python.exe -B -m gluomem_bench.optimization.unified_search_sensitivity
~~~

[Paired V1 and sensitivity results](sensitivity.json), [recomputed confirmation](confirmation.json), [original results](../README.md)

