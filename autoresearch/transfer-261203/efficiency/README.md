# Short-reader packet budget routing

The router chooses between the same unexpanded ranked packets with 2 KiB and 4 KiB caps. Its inputs are the runtime query and the 2 KiB packet. The short reader and graders match the fixed turn-policy experiment. The router receives no family, task, answer, or support labels.

The predeclared target requires at least 15% fewer reader input plus output tokens, a macro utility loss of at most 2 percentage points, and losses of at most 5 points in every family and abstention task. Added missing grades, stale outputs, unsafe fills and false abstentions fail the gate. Reader cost must stay within 110% of the control. The optimizer used discovery only. Real GEPA, SkyDiscover AdaEvolve and uniform random used the same seed policy and protocol, with 12 evaluations for each of two seeds. Forty-two distinct policies were evaluated across the six runs.

No searched mixed route qualified on discovery. The frozen sensitivity nominee uses the 2 KiB packet when it has 14 lines or fewer and reruns the local packer with a 4 KiB cap otherwise. Both GEPA seeds and one seed each for AdaEvolve and random found this rule. It routed 40 of 72 discovery requests to 2 KiB, saved 13.53% of reader tokens and matched baseline macro utility and safety. Always-2 KiB saved 41.01% and lost 3.28 points of macro utility, with family regressions beyond the floor.

Validation and confirmation are matched to the frozen main rosters by a digest of case identity and the exact reader payload. Already measured identical requests reuse their reader and grading receipts. The separate efficiency run sends unmatched 2 KiB packets only. The pinned DeepSeek route denies collection and the added spend cap is $1.60. Simulated serving latency includes both packet lookups when the router escalates to 4 KiB, plus the matched reader latency. The timing excludes optimizer work, the routing signal calculation and index construction.

On validation, the frozen rule routed 70 of 132 requests to the 2 KiB cap and reduced reader tokens by 14.81%. Macro utility fell from 60.06% to 58.39%. LoCoMo fell 8.33 percentage points, exceeding the family floor. The other four family utilities, abstention and action safety matched the 4 KiB control. The rule failed validation and the final panel evaluates the same frozen policy as a sensitivity check.

## Final sensitivity

| Policy | Equal-family utility | Reader token savings, first dispatch | Reader token savings, including retries | Missing grades |
| --- | ---: | ---: | ---: | ---: |
| Always 4 KiB | 64.55% | 0% | 0% | 8 |
| Always 2 KiB | 60.60% | 40.63% | 38.05% | 6 |
| Frozen router | 61.82% | 15.72% | 13.65% | 8 |

The frozen rule routed 254 of 532 requests to 2 KiB. Macro utility fell 2.73 percentage points and LoCoMo fell 8.02 points. Abstention and action safety cleared their gates, and there were no newly missing grades by request identity. The final result also fails the predeclared promotion criteria.

The efficiency run added 96 unique validation requests and 436 unique confirmation requests. There were zero paid signature overlaps with the main run. One validation and five confirmation technical failures each received one exact retry. The retries recovered zero grades. Total additional settled spend was $0.125582, with $0.064390 for reading and $0.061192 for grading. No spend is outstanding.

[Predeclared protocol](protocol.json) · [Discovery search](search.json) · [Frozen nominee](freeze.json) · [Discovery report](discovery/report.json) · [Validation report](validation/report.json) · [Confirmation report](confirmation/report.json) · [First-dispatch confirmation](confirmation/first-dispatch.json) · [Request and spend audit](audit.json)
