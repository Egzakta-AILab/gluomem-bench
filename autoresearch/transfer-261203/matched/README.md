# Matched confirmation against archived word and character controls

Both mixed reader configurations use the same frozen 4 KiB unexpanded turn ranker. The comparison joins by family, task, history and example. Each arm covers the exact same 532 cases, including 448 previously used public questions and 84 new synthetic questions. These are matched archival controls, so the comparison does not control for provider timing or independently rerun the historical readers and judges.

Wins, ties and losses use native normalized utility, including partial scores. Missing-as-zero follows the existing objective. Complete pairs exclude rows with a missing grade on either side. The uncertainty intervals use 10,000 paired Bayesian bootstrap draws at the history level within each family. A history shares its weight across tasks and arms. Scores average histories within tasks, tasks within families and families equally. Robust utility weights family macro at 80% and the weakest family at 20%. Intervals are descriptive, conditional on this roster and these adjudications, with no correction for multiple comparisons.

The audit matched public protocol and metric names wherever multiple graded rows were available, and regraded every scored mixed synthetic action from its saved text with the same exact-JSON V2 checker. The archived synthetic responses are represented by their recorded V2 receipts. Ties compare utility scores. The panel contains two LoCoMo histories, 110 LongMemEval-S histories, eight BEAM histories, four MemoryAgentBench histories, and 12 synthetic histories.

## anchor-4096-short vs word_seed

| Family | W/T/L, missing earns zero | W/T/L, complete pairs | Missing candidate/control | Weighted delta, pp [95% interval] | Complete-pair delta, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| LoCoMo | 10/98/4 | 10/98/4 | 0/0 | +3.94 [-4.32, +12.22] | +3.94 [-4.32, +12.22] |
| LongMemEval-S | 6/102/4 | 6/102/4 | 0/0 | +1.07 [-5.34, +7.57] | +1.07 [-5.34, +7.57] |
| BEAM 128K | 23/67/22 | 23/65/19 | 5/2 | -4.07 [-9.72, +1.39] | -2.39 [-8.05, +3.01] |
| MemoryAgentBench | 14/95/3 | 14/92/3 | 3/3 | +9.62 [+9.62, +9.62] | +10.36 [+10.36, +10.36] |
| Synthetic everyday | 2/78/4 | 2/78/4 | 0/0 | -1.54 [-4.64, +0.69] | -1.54 [-4.64, +0.69] |
| Overall (family macro) | 55/440/37 | 55/435/34 | 8/5 | +1.81 [-0.84, +4.41] | +2.29 [-0.35, +4.90] |

Robust utility difference with missing grades scored zero was +3.37 pp [+1.20, +5.45].

## anchor-4096-short vs char_seed

| Family | W/T/L, missing earns zero | W/T/L, complete pairs | Missing candidate/control | Weighted delta, pp [95% interval] | Complete-pair delta, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| LoCoMo | 12/89/11 | 12/89/11 | 0/0 | +0.34 [-1.44, +2.11] | +0.34 [-1.44, +2.11] |
| LongMemEval-S | 11/89/12 | 11/89/12 | 0/0 | -0.23 [-8.50, +7.95] | -0.23 [-8.50, +7.95] |
| BEAM 128K | 15/64/33 | 14/62/30 | 5/3 | -10.49 [-17.71, -1.64] | -9.90 [-16.75, -1.80] |
| MemoryAgentBench | 11/97/4 | 11/94/4 | 3/3 | +6.25 [+6.25, +6.25] | +6.73 [+6.73, +6.73] |
| Synthetic everyday | 2/77/5 | 2/77/5 | 0/0 | -1.88 [-6.88, +1.92] | -1.88 [-6.88, +1.92] |
| Overall (family macro) | 51/416/65 | 50/411/62 | 8/6 | -1.20 [-3.62, +1.37] | -0.99 [-3.34, +1.50] |

Robust utility difference with missing grades scored zero was +0.29 pp [-1.74, +2.34].

## anchor-4096-scope vs word_seed

| Family | W/T/L, missing earns zero | W/T/L, complete pairs | Missing candidate/control | Weighted delta, pp [95% interval] | Complete-pair delta, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| LoCoMo | 11/94/7 | 11/94/7 | 0/0 | -0.76 [-3.32, +1.81] | -0.76 [-3.32, +1.81] |
| LongMemEval-S | 6/99/7 | 6/99/7 | 0/0 | -1.63 [-8.60, +5.37] | -1.63 [-8.60, +5.37] |
| BEAM 128K | 24/68/20 | 23/67/19 | 2/2 | -1.75 [-9.21, +5.66] | -1.98 [-9.57, +5.93] |
| MemoryAgentBench | 12/94/6 | 12/91/6 | 3/3 | +5.06 [+5.06, +5.06] | +5.45 [+5.45, +5.45] |
| Synthetic everyday | 3/77/4 | 3/77/4 | 0/0 | -0.93 [-7.57, +5.01] | -0.93 [-7.57, +5.01] |
| Overall (family macro) | 56/432/44 | 55/428/43 | 5/5 | +0.00 [-2.49, +2.46] | +0.03 [-2.49, +2.55] |

Robust utility difference with missing grades scored zero was +1.01 pp [-0.98, +2.98].

## anchor-4096-scope vs char_seed

| Family | W/T/L, missing earns zero | W/T/L, complete pairs | Missing candidate/control | Weighted delta, pp [95% interval] | Complete-pair delta, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| LoCoMo | 13/85/14 | 13/85/14 | 0/0 | -4.36 [-8.30, -0.43] | -4.36 [-8.30, -0.43] |
| LongMemEval-S | 9/90/13 | 9/90/13 | 0/0 | -2.92 [-11.31, +5.41] | -2.92 [-11.31, +5.41] |
| BEAM 128K | 19/62/31 | 17/61/30 | 2/3 | -8.17 [-14.54, -0.09] | -9.61 [-14.80, -4.45] |
| MemoryAgentBench | 8/98/6 | 8/95/6 | 3/3 | +1.69 [+1.69, +1.69] | +1.82 [+1.82, +1.82] |
| Synthetic everyday | 2/78/4 | 2/78/4 | 0/0 | -1.27 [-5.90, +4.11] | -1.27 [-5.90, +4.11] |
| Overall (family macro) | 51/413/68 | 49/409/67 | 5/6 | -3.01 [-5.52, -0.34] | -3.27 [-5.62, -0.89] |

Robust utility difference with missing grades scored zero was -2.07 pp [-4.08, +0.06].

[Machine-readable results](results.json) · [Case-level join](pairs.csv) · [Reproduction script](analyze.py)
