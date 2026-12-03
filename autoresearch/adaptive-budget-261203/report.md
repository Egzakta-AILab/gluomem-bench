# Adaptive evidence budget replay

The preregistered rule selected fixed seed4k. Query-term coverage of the cheaper packet did not support routing between seed4k and the TRAIN-selected compact3k finalist. The feature and selection criteria were fixed before opening DEV grades. Every attributed grade and reader charge came from the original selected arm's measured call on that row. The replay made no hosted requests.

## TRAIN selection

The table covers 48 matched rows. Fitness uses the original history, task and dataset macro-aggregation. Reader totals include prompt and completion tokens. Reader spend excludes grader charges.

| Policy | Fitness | BEAM | Reader tokens | Reader USD | Seed rows |
|---|---:|---:|---:|---:|---:|
| Fixed seed4k | 0.4443 | 0.5393 | 56,755 | 0.009247 | 48 |
| Fixed compact3k | 0.5030 | 0.4642 | 45,018 | 0.006330 | 0 |
| Coverage below 0.2 | 0.5030 | 0.4642 | 45,018 | 0.006330 | 0 |
| Coverage below 0.4 | 0.5030 | 0.4642 | 45,018 | 0.006330 | 0 |
| Coverage below 0.6 | 0.4821 | 0.4643 | 46,159 | 0.006997 | 6 |
| Coverage below 0.8 | 0.4884 | 0.4893 | 50,167 | 0.008339 | 21 |

Fixed compact3k gained 5.86 points overall and saved 20.7% of reader tokens, while BEAM fell 7.51 points, outside the five-point guardrail. The two thresholds that used both arms lost quality against fixed compact3k. Those with lower thresholds served compact3k on every row, so they failed the minimum routing-share requirement.

## Paired DEV replay

| Policy | Fitness | Reader tokens | Reader USD | Seed rows |
|---|---:|---:|---:|---:|
| Fixed seed4k and selected policy | 0.4871 | 76,931 | 0.009611 | 64 |
| Fixed compact3k | 0.4399 | 60,481 | 0.008071 | 0 |

Fixed compact3k saved 21.38% of reader tokens and 16.02% of reader spend on the 64 matched rows. Fitness fell 4.72 points overall, 6.97 on BEAM, and 11.90 on LongMemEval. LoCoMo and MemoryAgentBench tied. The TRAIN-selected policy matched fixed seed4k and achieved zero savings, so it failed the promotion criteria.
