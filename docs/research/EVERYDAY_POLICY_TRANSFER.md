# Offline embedded memory transfer for everyday tasks

GEPA’s frozen policy supplied clean evidence on **14 of 24** held-out checkpoints where memory was useful and stayed silent on all **24 of 24** checkpoints where it should. It averaged **4.04 estimated packet tokens** per held-out checkpoint. AdaEvolve’s frozen policy stayed silent on all 48 checkpoints, matching no memory on this fixture. Both used 12 distinct training-policy evaluations, including the same fixed seed. Their shared cache performed 22 distinct training evaluations.

## Held-out results

| Policy | Target present / 24 useful | Clean target / 24 useful | Stayed silent / 24 silent | Stale injection / 48 | Estimated packet tokens / checkpoint | Utility |
|---|---:|---:|---:|---:|---:|---:|
| No memory | 0 | 0 | 24 | 0 | 0.00 | .500 |
| Fixed permissive read | 24 | 0 | 0 | 8 | 48.38 | .000 |
| GEPA | 14 | 14 | 24 | 0 | 4.04 | .792 |
| AdaEvolve | 0 | 0 | 24 | 0 | 0.00 | .500 |

GEPA supplied a clean target for 9 of 12 useful checkpoints from familiar workflows with fresh person/workspace groups and 5 of 12 from the two unseen workflows. It stayed silent at all eight withdrawn checkpoints and injected irrelevant text on one other checkpoint. The fixed read injected extra text at all 48 checkpoints. Eight of those packets included an older correction. The hard guard set its aggregate utility to zero. Raw current SDK responses at the GEPA depth still contained an older revision on 12 of 48 checkpoints, as active frame text without a current source. The verified-source filter prevented that text from reaching an injection packet. Scope probes covered tenant, principal, and namespace separately. Current recall returned no cross-scope private text and no exact withdrawn target text in this fixture.

## Method

The inventory contains 144 longitudinal checkpoints in 24 isolated person/workspace groups, with 96 checkpoints used for training and 48 held out. Each group covers a task before memory is available, an initial record, a correction, a related task, an unrelated task, and a task after withdrawal. Four held-out groups repeat training workflows with new people, workspaces, and topics. Four use unseen workflows for expense filing and volunteer handover. Other workflows include preparing a shipment, drafting a welcome note, planning workshop setup, and preparing an event checklist. The replay writes duplicate and near-matching records, plus same-topic private records in separate scopes.

The source uses a real GluoMem EmbeddedMemoryClient and a temporary SQLite store. It writes messages through ingest_event, updates them via event revisions or explicit correct_memory, and withdraws records using source retraction or forget_memory. Current reads pass an explicit scope and require active frames. Verified-only candidates also require matching verified provenance for every injected source span. The policy reads the request text, caller scope, and live SDK result. Evaluation alone uses fixture labels and expected evidence. GEPA and AdaEvolve search depth, source verification, lexical relevance, source count, and token budget. The script writes both winning configurations and optimizer traces before opening any held-out histories.

The useful-task score gives half credit for the target and another half for the target without irrelevant or unverifiable material. Silent checkpoints earn credit when the packet is empty. Utility weights the two buckets equally after averaging within each person/workspace group. Injecting forbidden private or older content zeros aggregate utility. Token estimates use the SDK’s UTF-8-bytes-per-four approximation, excluding transport and metadata.

## Scope of the evidence

The measure is whether an opt-in policy exposes the right evidence to a workflow. Generated plans, tool execution, and human task success were outside the study. The synthetic requests use structurally similar workflows and relatively explicit lexical clues. Correction and withdrawal mechanisms vary across groups, and the fixture does not isolate their effects from workflow differences. The replay used deterministic mock embeddings and skipped model extraction, reranking, live traffic, and paid calls. The fixed read is an experimental comparator. No product defaults changed.

From the benchmark repository, run the script with its Python environment and the pinned SkyDiscover Python 3.13 environment available. The optional --sky-python argument overrides the default interpreter path.

    .\.venv\Scripts\python.exe docs/research/everyday-policy-transfer.py --out ../tmp/everyday-policy-transfer

[Reproduction source](./everyday-policy-transfer.py) · [Frozen policy and optimizer receipts](./everyday-policy-transfer-freeze.json) · [Measured results](./everyday-policy-transfer-results.json)
