# Question-level metrics for memory optimization

## Benchmark protocols

| Benchmark | Answer metric and unit | Interpretation |
|---|---|---|
| LoCoMo | Official QA code applies token F1 after normalization and Porter stemming. It splits multi-hop answers by comma, averages each reference component’s best match, and uses the first semicolon-delimited gold answer for category 3. The source evaluator has a separate category-5 refusal rule. | The archived GluoMem comparison uses binary semantic judgment on categories 1–4. Its agreement with the benchmark F1 was not measured. [Official QA evaluator](https://github.com/snap-research/locomo/blob/main/task_eval/evaluation.py), [benchmark paper](https://arxiv.org/abs/2402.17753), [archived comparison](MEMORY_ITERATION_2026_12_03.md) |
| LongMemEval | One correct/incorrect LLM verdict per question. The rubric uses question type and an abstention marker in the question ID. | The saved S and Oracle runs use the pinned rubric with DeepSeek and parse whole-response yes/no. Upstream searches the verdict for “yes.” S and Oracle share question IDs and vary context, so a shared question belongs to the same evaluation group. [Official QA evaluator](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py), [benchmark paper](https://arxiv.org/abs/2410.10813) |
| BEAM | Per-question mean rubric nugget satisfaction uses 0, 0.5 and 1. Event ordering uses normalized Kendall tau-b after event alignment. | The pinned local report averages questions within history and ability before averaging histories. The alternate calibrated F1-weighted ordering score has a separate protocol. Undefined native ordering stays blank. [Benchmark paper, §2 and Appendix H](https://openreview.net/pdf?id=y59hf5lrMn), [native scorer](../../gluomem_bench/bench/beam_scoring.py), [alternate evaluator](../../gluomem_bench/bench/beam_eval.py) |
| MemoryAgentBench | Source-specific substring match, strict exact match, recommendation Recall@5, rubric-judged QA accuracy, or summarization F1. | Record the source and metric for every occurrence. Recommendation Recall@5 grades answer recommendations. Use the pinned scorer for saved judgments and objective score replay. [Official metric mapping](https://github.com/HUST-AI-HYZ/MemoryAgentBench#-clarification-on-evaluation-metrics), [benchmark paper](https://arxiv.org/abs/2507.05257), [native scorer](../../gluomem_bench/bench/mab_suite.py) |

## Historical evidence

The offline importer preserves scored zero, fractional native credit, missing rows, invalid or absent judging, reader failure and context overflow. Its history identifiers come from the frozen evaluation units. The saved artifacts lack verified cross-history user IDs. LoCoMo’s paired export can identify a missing side when either arm has the question.

| Local export | Scored question outcomes | History groups |
|---|---:|---:|
| LoCoMo raw episodic | 823 correct of 1,540 | 10 |
| LongMemEval-S raw episodic | 323 correct of 500 | 500 |
| LongMemEval Oracle raw episodic | 347 correct of 500 | 500 |
| LoCoMo paired source lookup | 64 correct of 150 in each arm | 1 |
| BEAM historical BM25 leaf | 18 nugget and 2 event-ordering scores replayed | 1 |
| BEAM interrupted GluoMem leaf | 7 scored, 1 unjudged, 12 missing | 1 |
| MAB historical GluoMem conflict leaf | 100 scored substring matches | 1 |

The BEAM and MAB import paths expect an individual history/system leaf containing its frozen plan and predictions. BEAM replays the saved bound judge calls with the pinned native scorer. MAB imports the saved per-question native values with source and revision checks. For full MAB artifact and score verification use the campaign verifier. The inspected archive examples were BEAM continuation history 1 with BM25, BEAM initial history 2 with GluoMem, and MAB full-matrix job 0021 with GluoMem. These replays use saved outcomes. [Offline importer](../../gluomem_bench/optimization/multitask_outcomes.py), [MAB campaign verifier](../../gluomem_bench/bench/mab_campaign.py)

New answers can use the same rubric dispatch with caller-owned metered transport. The live dispatcher caps BEAM at 128 judge calls per answer and caps MAB summary verdicts at 512 output tokens per rubric component. Invalid or undefined judgments remain unavailable. A loose MAB shard needs the pinned full archive for native case binding. [Live grader](../../gluomem_bench/optimization/multitask_grading.py)

## Optimizer interfaces

- GEPA’s custom adapter can return individual example evaluations and reflective feedback. Its public optimizer supports instance, objective, hybrid and example-by-objective frontiers. Stay within measured native slices and retain the benchmark, task, metric, protocol and example IDs in evaluator records. [GEPA optimizer API](https://gepa.dev/api/core/optimize/), [GEPA adapter guide](https://github.com/gepa-ai/gepa/blob/main/docs/docs/guides/index.md)
- SkyDiscover’s evaluator can emit an explicit scalar, named metrics and artifacts. AdaEvolve supports configured Pareto objectives. SkyDiscover averages numeric outputs if the ordinary evaluator omits the scalar, so use explicit objectives and keep measurement metadata outside the scalar calculation. [SkyDiscover evaluator reference](https://github.com/skydiscover-ai/skydiscover/blob/main/skydiscover/optimize/README.md)

## Matched comparisons and acceptance

The working objective counts missing answers as zero to discourage optimizing for skipped cases. This score combines downstream quality and completion. A missing or invalid judgment yields no native answer win or loss. The matched report retains all frozen roster items, reports grade status for both candidates and rejects native metric or protocol mismatches. It shows a pooled normalized delta across paired questions and a macro normalized delta that first weights histories equally inside a task, then observed tasks equally within each benchmark, then observed benchmarks equally. Both summaries are descriptive composites of different task metrics. The native per-task table takes precedence when interpreting a concrete task.

Fixed-roster bounds let each missing native utility range over [0, 1]. They describe uncertainty from missing grades, without a confidence level. The case roster clusters questions within histories and benchmark groups. A development LoCoMo slice drawn from one conversation does not estimate variation across conversations. The leave-one-benchmark-out table removes each benchmark from aggregation over the **same predictions**. It measures sensitivity to benchmark composition. Retraining on the other three and evaluating the fourth requires separate frozen experiments with candidate selection and tuning kept within the training three.

Use eligibility/privacy and predeclared serving budgets as constraints. On the matched roster, compare measured resource use and grading or group coverage alongside native task deltas. Consider Pareto dominance only when the candidate passes those constraints and comparable coverage is sufficient to establish that native tasks and required resources meet their prespecified tolerances. A higher scalar cannot establish dominance when an observed task regresses, histories are missing, or completion changes the paired composition. Keep development results exploratory and reserve acceptance for a predeclared independent panel and explicit per-task regression tolerances. Ask latency includes reader response time under the recorded service conditions, and judge calls track evaluation effort separately. [Paired report](../../gluomem_bench/optimization/multitask_contrast.py)
