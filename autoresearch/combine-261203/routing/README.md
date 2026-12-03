# Cached selector between character density and turn retrieval

Keep fixed character-density retrieval under the existing safeguards. The best validation router improved robust utility by 1.25 percentage points but reduced BEAM abstention utility by 50 points on three cases. The frozen exploratory replay improved confirmation robust utility by 0.97 points while adding one synthetic false abstention. Always using the turn retriever produced the cheapest of the three main arms and the highest MemoryAgentBench utility, alongside a 10.49-point BEAM loss.

## Exact matched cases

| Split | LoCoMo | BEAM | LongMemEval-S | MemoryAgentBench | Synthetic everyday | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Discovery | 12 | 12 | 12 | 12 | 24 | 72 |
| Validation | 24 | 24 | 24 | 24 | 36 | 132 |
| Confirmation | 112 | 112 | 112 | 112 | 84 | 532 |

The join used the dataset, task, group, and example ID. Every planned mixed turn case had archived outcomes for both word and character controls, using the fresh carry receipts for the 84 synthetic confirmation cases. The replay reconstructed and matched all three archived packet hashes on all 736 cases. Each evidence input was at most 4,096 UTF-8 bytes. Public outcomes share the same native grader contract within each case. Discovery and validation synthetic controls use the archived V1 action grade receipts. A prior sensitivity found no provable V2 score correction on those two splits. Confirmation uses the fresh carry V2 grades and the mixed V2 receipts. [V2 sensitivity](../../unified-261203/search/score-v2-sensitivity/README.md)

## Search and frozen policy

GEPA 0.1.4, SkyDiscover AdaEvolve 0.2.0 at commit c30ca1907b0084c7ef2d2ed4b6398d181a3fad0c, and uniform random search each ran 24 distinct evaluations, including the common fixed-char seed, at seeds 42, 187, and 10943. There were 143 unique encoded policies across nine runs in the 240-option space. Training used 80% equal-family utility and 20% weakest-family utility, with soft penalties for material family and abstention regressions, cost, added missing or unsafe answers, and extra packet builds. It averaged case scores within history, then histories within tasks and tasks within families, counting missing grades as zero. Validation screened against fixed char with a 5-point maximum loss per family or tracked abstention task, a 10% reader cost and token cap, and no added missing grades or synthetic safety errors.

GEPA's best penalized discovery objective across its seeds was 56.78%, AdaEvolve's was 56.96%, and random's was 56.84%. The selected exploratory nominee came from random. It checks whether a single line accounts for at least 70% of the distinct query content terms found anywhere in the 4 KiB turn packet. When that condition holds and the query lacks broad-coverage cues such as “all”, “across”, or “summarize”, it serves the turn packet. Otherwise it serves character-density evidence. The router uses request text and evidence from the caller's permitted memory view.

| Validation arm | Robust utility | Tokens | Settled reader USD |
| --- | ---: | ---: | ---: |
| Fixed character density | 46.09% | 128,938 | 0.021327 |
| Fixed turn | 48.05% | 124,167 | 0.019417 |
| Fixed word BM25 | 44.80% | 125,326 | 0.018116 |
| Frozen exploratory router | 47.34% | 126,272 | 0.020404 |

The exploratory router chose turn on 65 of 132 cases and built 60 extra packets. It scored below fixed turn on validation robust utility. The BEAM abstention gate blocked both concentration-rule nominees even though the leading nominee's overall BEAM loss was 0.62 points. No searched router passed validation. Frozen production selection was fixed char. [Search](search.json) · [Freeze](freeze.json)

## Confirmation

| Arm | Robust utility | Family macro | Weakest family | Tokens | Settled reader USD | Missing grades |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed character density | 61.02% | 65.76% | 42.06% | 578,569 | 0.079806 | 6 |
| Fixed turn | 61.31% | 64.55% | 48.31% | 551,815 | 0.077875 | 8 |
| Fixed word BM25 | 57.94% | 62.75% | 38.69% | 563,462 | 0.076538 | 5 |
| Frozen exploratory router | 61.99% | 65.86% | 46.53% | 565,428 | 0.078475 | 6 |

Each counterfactual arm accounts for one archived reader call per case. Settled amounts and prompt plus completion tokens come from the ledger. These costs exclude grading and local retrieval. The exploratory router chose turn 233 times and performed 239 extra packet builds, affecting 44.9% of cases. Against fixed char there were 21 paired improvements, 21 declines, 484 ties, and six cases with a missing grade. The router passed the confirmation abstention and family floors but introduced one synthetic false abstention. Fixed turn added three false abstentions and two missing grades.

| Confirmation family | Fixed char | Fixed turn delta | Exploratory router delta |
| --- | ---: | ---: | ---: |
| LoCoMo | 58.11% | +0.34 pp | −0.40 pp |
| BEAM 128K | 63.11% | −10.49 pp | −3.04 pp |
| LongMemEval-S | 77.84% | −0.23 pp | +1.59 pp |
| MemoryAgentBench | 42.06% | +6.25 pp | +4.46 pp |
| Synthetic everyday | 87.67% | −1.88 pp | −2.12 pp |

The artifact froze policy selection before reading confirmation case grades. Public and synthetic confirmation examples and answers had already been used in the earlier archive studies. LoCoMo confirmation has two histories and MemoryAgentBench four. This is an exploratory archived replay with dependent questions. No fresh paid reader, judge, or optimizer call was made. The carry receipt join was corrected after freeze to use the arm in the receipt stage and exclude reconciled pre-dispatch DNS failures. The runtime code and frozen policy stayed identical. [Confirmation](confirmation.json)

## Local 256 KiB serving check

The executable path returns one packet for a single reader call. Exact serving-packet reconstruction passed for representative cases from all five families under both frozen policies, spanning both branch outcomes where available. The timing check used four exactly 256 KiB histories made from representative public source units and 11 repeated requests per mode. Typical local p50s for fixed char were 12–22 ms. Exploratory router p50s were 0.34–21.44 ms with a prebuilt turn index, and 21.82–41.37 ms when it built the index per request. Exploratory p95 reached 40.80 ms with a prebuilt index and 84.27 ms with per-request index construction. Initial turn index creation took 13.28–62.38 ms. These repeated-query measurements can benefit from lexical caches and exclude API and product ingestion times. The code accepts an existing turn index for the same permitted history. [Per-history timings](confirmation.json)

From the benchmark root, use a fresh writable output directory and the local archive and ledger.

```powershell
.venv/Scripts/python.exe -B -m gluomem_bench.optimization.combine_routing_study search --out autoresearch/combine-261203/routing-rerun
.venv/Scripts/python.exe -B -m gluomem_bench.optimization.combine_routing_study confirm --out autoresearch/combine-261203/routing-rerun
```
