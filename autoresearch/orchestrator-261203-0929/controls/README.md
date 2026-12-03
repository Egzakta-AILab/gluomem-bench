# Same-question memory controls

All arms used the live seed instructions, DeepSeek model and native grading. The no-memory arm passed an empty memory field. The annotated-support arm passed only resolved native turn references in dated source order under the same 4,096-byte cap. It excluded unanswerable and unlabeled rows, including all MemoryAgentBench rows. Of the 43 annotated candidates, 39 fit in full, three fit partially and one oversized turn left its packet empty and was excluded before dispatch. There was one ungraded seed answer, counted as zero in the objective. Both control arms were fully graded.

| Matched rows | No memory | Seed retrieval | Annotated support |
| --- | ---: | ---: | ---: |
| All 64 | .16370 | .47246 |  |
| 42 with some annotated support | .10848 | .52654 | .80565 |
| 39 with complete annotated support | .12779 | .51673 | .81115 |
| 3 with partial annotated support | .04882 | .40833 | .53333 |

The seed beat no memory by 30.88 points across the 64-row panel. Among 63 jointly graded items, 23 favored the seed, three favored no memory and 37 tied. On eligible rows, annotated support beat seed retrieval by 27.91 points. The complete-support gap was 29.44 points.

| Source | No memory, all | Seed, all | No memory, eligible | Seed, eligible | Support, eligible | No memory, full | Seed, full | Support, full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BEAM 128K | .26789 | .44042 | .18654 | .41991 | .68778 | .24447 | .39048 | .70429 |
| LoCoMo | .00000 | .50000 | .00000 | .43750 | .81250 | .00000 | .43750 | .81250 |
| Controlled LongMemEval-S | .26190 | .76190 | .13889 | .72222 | .91667 | .13889 | .72222 | .91667 |
| MemoryAgentBench | .12500 | .18750 |  |  |  |  |  |  |

Five support-only answers scored zero with complete annotated turn coverage. The cases were two LoCoMo open-ended questions, one LoCoMo temporal question, one BEAM instruction-following task and one LongMemEval temporal question. Two other full-coverage BEAM answers scored partially. Turn coverage therefore leaves a measurable reader and annotation gap.

| Arm and stage | Requests | Input tokens | Output tokens | Cost | Provider p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| No memory, answer | 64 | 5,328 | 4,368 | $0.002730 | 4,171 ms |
| Seed, answer | 64 | 71,597 | 5,511 | $0.011702 | 5,351 ms |
| Support, answer | 42 | 10,235 | 4,251 | $0.003913 | 4,023 ms |
| No memory, grade | 80 | 45,678 | 3,699 | $0.008656 | 1,890 ms |
| Seed, grade | 101 | 48,688 | 3,927 | $0.008570 | 2,021 ms |
| Support, grade | 89 | 44,034 | 3,691 | $0.007503 | 2,594 ms |

The two control arms used 275 requests and cost $0.022802 against their shared $6 cap. The seed usage above comes from the main live run. [Paired results](paired.json) · [Stage usage](stage-usage.json)
