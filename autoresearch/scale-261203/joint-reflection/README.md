# Terra-reflected search for a shared evidence budget

**Keep the 4 KiB default.** Widening the budget router to two query/packet tests and reflecting with Terra found a policy that saved 12.00% of reader tokens on 934 confirmation requests. It missed both quality safeguards, losing 1.49 percentage points of equal-family utility and 5.92 points on LoCoMo. No candidate passed all validation gates. [Frozen selection](selection.json) · [Full phase results](results.json)

The serving policy combines two threshold tests with AND or OR to choose 2 KiB, and uses 4 KiB otherwise. Signals come only from the query and compact packet. GEPA, AdaEvolve and random each evaluated 24 distinct settings per seed, with matched seeds 31 and 89 and 135 distinct settings across all runs. Some settings made identical lane choices. The three methods reused the same seven-family reader outcomes and receipts. The split had 191 discovery, 207 validation and 934 confirmation requests with disjoint histories. This is a follow-up on the existing archive, whose earlier-policy validation and confirmation findings were known. The new method choices were frozen before their confirmation scoring. [Design freeze](freeze.json) · [Roster and evaluation audit](audit.json)

| Validation-selected policy | Validation token savings | Validation macro change | Validation worst loss | Confirmation token savings | Confirmation macro change | Confirmation worst loss |
|---|---:|---:|---:|---:|---:|---:|
| Earlier one-rule challenger | 7.32% | −0.57 pp | 4.17 pp | 7.22% | −1.22 pp | 5.92 pp |
| Reflected GEPA | 8.01% | −0.73 pp | 4.17 pp | 7.82% | −1.40 pp | 5.92 pp |
| Reflected AdaEvolve | **14.31%** | −0.68 pp | 4.17 pp | **12.00%** | −1.49 pp | 5.92 pp |
| Seed-matched random | 6.99% | −0.11 pp | **0.78 pp** | 4.56% | **−0.22 pp** | **1.63 pp** |

AdaEvolve chose 2 KiB when coverage was below 45 or the packet-line signal was below 75. It chose the compact lane on 375/934 confirmation requests and saved 7.44 percentage points more reader tokens than random, at 1.27 points lower equal-family utility. On individual requests it beat random 11 times, lost 28 times and tied 895 times. Random had the highest discovery winner fitness on both seeds. Both reflected methods and random preserved the original abstention and recorded-error safeguards on confirmation. Neither reflected method produced a deployable gain on this archive. [Confirmation comparisons](results.json) · [Pairwise outcomes](audit.json)

Terra received candidate settings and aggregate discovery statistics only. The largest request was 5,455 bytes. The 18 completed calls supplied six accepted GEPA proposals and ten accepted AdaEvolve proposals. The final nominated policies arose from local search steps after reflection. There were no new reader calls. The teacher consumed 30,088 input and 4,221 output tokens, settled at the conservative ledger ceiling of **$0.200314** with zero pending, and had a standard-rate estimate of **$0.051193**. [Aggregate proposals](teacher.jsonl) · [Budget and receipts](usage.json)
