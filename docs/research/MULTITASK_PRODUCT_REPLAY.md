# Archived GluoMem product baselines

These are prior measurements from GluoMem writer, retrieval and serving paths, replayed locally from saved receipts. The benchmark families used different deployments, readers or judges and cannot form a common product ranking. The joint prompt/program candidates have no product results in these archives.

| Archived scope | GluoMem | Matched controls | Coverage and metric |
|---|---:|---:|---|
| LoCoMo categories 1–4, one conversation | 62/150 | Mem0 118/150, Cognee 89/150 | 150 complete pairs per control. Adapted binary semantic QA with the same DeepSeek reader and judge. GluoMem uses the mapped-human source-event projection. |
| LongMemEval-S, three previously selected development histories | 3/3 | Mem0 2/3, Cognee 2/3 | Pinned task-specific binary QA rubric with the same DeepSeek reader and judge. Three complete pairs per control. |
| LongMemEval Oracle, one previously selected development history | 1/1 | Mem0 1/1, Cognee 1/1 | One complete pair per control. Same deployment and rubric as the archived S trial, with an Oracle history. |
| BEAM 100K, six verified matched continuation histories, nugget abilities | 0.409 | BM25 0.432 | Pooled mean over 108 scored questions per arm. The JSON reports each rubric ability separately. |
| BEAM 100K, same history roster, event ordering | 0.193 | BM25 0.199 | Pooled native normalized Kendall tau-b over 12 scored questions per arm. |
| MemoryAgentBench, one verified 6K conflict source history | 35/100 | Mem0 0/100, no-memory 0/100 | Source-specific substring exact match, all 100 paired. The roster uses one history and gives no evidence on other MAB families. |

The selected BEAM continuation directory had 12 visible GluoMem 100K leaves, seven complete and five incomplete. One completed product leaf lacked an admissible matching BM25 leaf in that directory. Its native results are included in the aggregate JSON’s product-only section, giving 140 scored questions over seven histories. This deliberately scoped replay leaves earlier or other BEAM campaign roots outside its denominator. MAB BM25, dense and hybrid lacked complete sealed leaves on the selected roster. The four-question LongMemEval comparison includes the recovered GluoMem write and the audited Cognee readback leaves selected by the original report. The MAB scores come from the sealed native-score receipts and the BEAM scorer independently replays the bound saved judge calls in this report. [Redacted receipt](multitask-product-replay.json), [LoCoMo comparison](DEEPSEEK_LOCOMO_COMPARISON.md), [LongMemEval comparison](DEEPSEEK_LONGMEMEVAL_COMPARISON.md)

## Reproduce the receipt

From the benchmark repository, supply the local archive directories and the original frozen pilot manifest. Paths in the JSON are relative to their archive; the receipt contains SHA-256 values and aggregate statistics. It excludes question or answer text, source messages, request payloads and store contents.

```powershell
.venv/Scripts/python.exe -B -m gluomem_bench.optimization.multitask_product_replay `
  --deepseek-archive ../tmp/deepseek-suite-50 `
  --pilot-plan ../tmp/deepseek-pilot-20261202/plan.json `
  --comprehensive-archive "$($env:USERPROFILE)/AppData/Local/gluomem-evaluations/comprehensive-20261017" `
  --output docs/research/multitask-product-replay.json
```

The LoCoMo replay verifies eligible IDs against the dataset bytes and checks the model of every scored reader and judge receipt. The LongMemEval replay uses the frozen pilot roster, source hash and pinned rubric reference, binds results to question IDs, and checks the final reader and judge receipts. BEAM requires sealed plan, predictions and profile and then matches plans after removing the system label. MAB requires sealed cases, predictions, profile and protocol, with byte-identical cases/profile and matching protocol metadata except for the system label. Historical search systems can differ in memory contents and retrieval by design. [Replay CLI](../../gluomem_bench/optimization/multitask_product_replay.py)

## Product transfer still to measure

- **Writer and eligibility.** The joint panel ranks archived source units. A product port must map any additional evidence back to actual source events and validate actor, tenant, time, revocation and expiry before indexing and again before serving. Measure whether upstream writer/consolidator retained eligible evidence, whether correcting facts replaced stale ones, and whether retracted sources stay unavailable. The LoCoMo replay checks a benchmark-side speaker-role projection, and the MAB archive covers only one conflict document history.
- **Retrieval and packing.** Map candidate ranking and packing settings to product retriever controls, inspect production hybrid lanes and frame/provenance IDs, and keep the serving tokenizer’s budget in the protocol. Bench byte limits do not establish equivalent production token use. Measure reader-visible source support separately from native answer quality, and preserve the production baseline’s enrollment and context limits across paired arms.
- **Serving.** Keep the reader, native grader, request settings, budget and roster common within each deployment. Cross the prompt and retrieval changes in separate arms to establish their incremental effects. Report latency, model calls, tokens, cost and completion alongside per-task quality and group coverage. Use fresh histories and predeclared tolerance before promotion. The present archives offer no complete common four-benchmark product panel, and no archived comparison includes the newly proposed joint candidates.
