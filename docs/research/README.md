# Research archive

The [memory systems benchmark report](MEMORY_SYSTEM_REPORT.md) summarizes the matched product comparison, source lifecycle and write costs, six-family answer-level optimization, and the next release tests.

The [semantic memory iteration](SEMANTIC_MEMORY_ITERATION.md) tests local transcript embeddings in the SDK, compares them with Mem0 and Cognee, and evaluates answer-level budget optimization across six task families.

The [larger GluoMem campaign](LARGE_MEMORY_CAMPAIGN.md) compares seven task families, tests GluoMem against Mem0 and Cognee, and measures action verification, personalization, meeting retrieval and persistent index performance.

The [parallel memory experiments](MEMORY_COMBINATION_EXPERIMENTS.md) compare ranking fusion, per-query routing, historical-lineage selection, meeting passage retrieval and a disk index with exact packet parity.

The [turn retrieval transfer study](TURN_RETRIEVAL_TRANSFER.md) evaluates a new embedded GluoMem reader on everyday conversations, public question answering and real meeting summaries, with paired results against earlier retrieval policies and native Mem0 and Cognee.

The [unified memory comparison](UNIFIED_MEMORY_COMPARISON.md) runs one five-family optimization objective and compares native GluoMem, Mem0 and Cognee on the same public histories and everyday requests.

The [decision reader and preference retention experiment](DECISION_READER_AND_RETENTION.md) tests tool arguments, public question answering, sentence and retrieval ablations, and revocable 180-day retention.

The [source-first chat trial](FIELD_PRODUCT_ITERATION.md) measures the new chat writer, hybrid retrieval, and evidence compression on tool requests and conversational changes.

The [chronological product trial](CHRONOLOGICAL_PRODUCT_TRIAL.md) compares real GluoMem, Mem0 and Cognee writes and action arguments, including native history, withdrawal, interference and lifetime costs.

The [scaled GEPA and SkyDiscover campaign](SCALED_OPTIMIZER_CAMPAIGN.md) compares retrieval and reader policies across four live benchmarks, with separate checks on everyday workflows and personal preferences.

The [second lookup transfer experiment](SECOND_LOOKUP_TRANSFER.md) tests fixed context budgets and local and model-directed follow-up searches on 48 questions drawn from reserved groups and traces where evidence was lost.

The [reader efficiency iteration](READER_EFFICIENCY.md) compares evidence budgets across four benchmarks and tests the compact GluoMem source format with a real reader.

The [four-benchmark memory objective](MULTITASK_MEMORY_OBJECTIVE.md) reports a joint GEPA and AdaEvolve experiment, same-question memory controls, transfer failures and the next product experiments.

The [December 3 live iteration](MEMORY_ITERATION_2026_12_03.md) compares two product retrieval changes, verified source search, a Terra-guided GEPA writer, and SkyDiscover policies with measured costs and transfer results.

For the current executable experiments, model routes, measurements and research decisions, see the [everyday memory optimization campaign](MEMORY_OPTIMIZATION_CAMPAIGN.md).

These documents record the original research phase of GluoMem (July 2026). They are
kept for reference. They are not the current specification of supported behavior,
and their benchmark numbers are not currently reproducible.

| Document | What it is | Status |
|---|---|---|
| [PAPER.md](./PAPER.md) | Experimental design and paper plan | Plan; the tuning engine and `make reproduce` were never built |
| [RESULTS.md](./RESULTS.md) | LoCoMo campaign narrative | Historical report; run directories missing |
| [LOCOMO_RESULTS.md](./LOCOMO_RESULTS.md) | LoCoMo summary | Historical report; run directories missing |
| [LONGMEMEVAL_RESULTS.md](./LONGMEMEVAL_RESULTS.md) | LongMemEval summary | Historical report; run directories missing |
| [EVIDENCE_INVENTORY.md](./EVIDENCE_INVENTORY.md) | What exists, what moved, what is missing, with hashes | Current |

The governing documents for the code remain [README.md](../../README.md),
[GluoMem SPEC.md](https://github.com/Egzakta-AILab/GluoMem/blob/main/SPEC.md), and
[GluoMem DESIGN.md](https://github.com/Egzakta-AILab/GluoMem/blob/main/DESIGN.md).
