# Source-first chat memory

Use source-first ingestion and native hybrid retrieval for an assistant remembering a user's plans, instructions, and preferences. Store each user turn as a verified episode. The downstream reader can then see the original wording and combine details that an extractor might split or drop. Explicit corrections can retain a version history, and source withdrawal goes through the normal lifecycle. Applications that require extracted facts or graph relations need a separate enrichment path. The default episode retention is 90 days from ingestion.

## Six chronological workflows

Six fresh, invented histories contain 27 initial writes, six corrections, six withdrawals, and 54 action requests. All systems received the same tool argument names and the same DeepSeek V4.1 Flash reader via OpenRouter. Embeddings used the same local MiniLM model. GluoMem's optional reranker was disabled. The native hybrid configurations allowed 4,096 UTF-8 bytes and expanded retained versions on explicit historical requests. The evaluation replayed the model's tool arguments against the expected values. [Protocol and amendment](../../autoresearch/field-product-261203/protocol.md)

| Configuration | Exact actions / 54 | Tokens for writes + reads | API USD | Lookup p95 | Lookup + reader p95 |
|---|---:|---:|---:|---:|---:|
| Existing GluoMem writer and hybrid retrieval | 41 | 131,497 | 0.020370 | 25 ms | 1.13 s |
| Source-first writer and hybrid retrieval | **48** | **25,086** | **0.003458** | 20 ms | 1.32 s |
| Source-first, hybrid with compact citations at 1,536 bytes | 48 | 19,668 | 0.002245 | 20 ms | 1.48 s |
| Source-first, hybrid with compact citations at 4,096 bytes | 46 | 21,910 | 0.002547 | 20 ms | 1.14 s |
| Source-first and field-aware retrieval at 1,536 bytes | 39 | 16,228 | 0.002190 | 1.3 ms | 1.92 s |
| Source-first and optimizer-selected 640-byte retrieval | 36 | 12,815 | 0.001801 | 1.2 ms | 1.20 s |
| Mem0 ordinary search | 45 | 235,846 | 0.007310 | 105 ms | 1.52 s |
| Mem0 with explicit version lookup | **50** | 236,230 | 0.007410 | 105 ms | 1.52 s |

These are standalone equivalent model charges for serving each configuration once. Shared responses to byte-identical requests were paid once. Local embedding, storage and machine costs are excluded. Read latency includes the hosted reader and varies with provider conditions. [Complete scorecard](../../autoresearch/field-product-261203/field-results.tsv) · [Per-task scores, paired effects and reconciliation](../../autoresearch/field-product-261203/results.json)

Source-first hybrid gained ten exact actions and lost three against the existing writer. The 95% history-bootstrap interval for the difference is 0 to +27.8 percentage points. It recovered all eight two-field actions and all six requests for a surviving independent source. It missed one of two cross-project requests, two of six explicit overrides, two of six withdrawal actions, and one current-state request. Four outputs contained a forbidden value, compared with six from the existing setup and two from version-aware Mem0. None of the source-first packets or answers contained a value traced to a withdrawn source by the audit. The forbidden-value metric also covers neighboring or superseded values.

The 39 GluoMem mutations took 157.3 seconds with extraction and 0.765 seconds with source-first. The writer went from 98 model calls to zero. The p95 end-to-end request took 0.19 seconds longer. Lower lookup time and cheaper ingestion therefore do not imply faster hosted answers.

## What transferred to conversational changes

Four separately frozen conversations contain 20 dated user–assistant exchanges, including naturally worded changes. The input was ingested in order. No correction API or subject label identified a change. The 28 requests included 20 tool calls, four ordinary known answers, and four unrelated requests where the model should abstain. The no-hint chat reader used verified quotations in native hybrid order at a 1,536-byte cap. The incumbent used the original format at 4,096 bytes. The conversation test compares these served configurations. The 54-action trial above isolates the writer swap at equal byte limits. [Chat protocol](../../autoresearch/field-product-261203/chat-transfer/protocol.md)

| Configuration | Exact tool calls / 20 | Ordinary / 8 | Total / 28 | Writes + reads, USD |
|---|---:|---:|---:|---:|
| Existing setup | 16 | 7 | 23 | 0.016649 |
| Source-first, hybrid with verified quotations | 16 | 8 | **24** | **0.001617** |
| Source-first with tool-field retrieval hints | 9 | 8 | 17 | 0.001164 |
| Source-first, hybrid with compact citations | 15 | 7 | 22 | 0.001443 |

Source-first reduced median write latency from 6.76 seconds to 22 ms per two-message exchange. Tool-call accuracy tied overall, with two paired gains and two losses. Native retrieval recovered both the rescheduled piano lesson and its binder color. For a revised dinner time, the correct passage reached the reader and it answered null. All four configurations missed a quiet-reminder setting despite having the instruction. Exact matching also penalized legitimate variations such as “19:00” and “7 p.m.”. All four unknown requests returned null in every configuration. This is a small test of short conversations with user-authored information. Assistant-only knowledge and long-term retention need independent evaluation. [Evidence and scoring audit](../../autoresearch/field-product-261203/chat-transfer/results.md)

## What compression and optimization taught us

Replaying all 28 no-hint requests with the exact simulated retrieval clock reproduced every model input byte for byte. The live stores created 20 source-first episodes, all due to expire 90 days after ingestion. Only four of 55 frames from the existing writer were episodes. A durable user preference may disappear earlier under the tested configuration. This trial establishes immediate recall; it supplies no evidence after those expiry dates. [Clock and retention audit](../../autoresearch/field-product-261203/chat-transfer/clock-audit.json)

GEPA, SkyDiscover AdaEvolve, and matched random search each evaluated four policy configurations on the same 18 older training actions. Each could change the evidence budget and use of caller hints. The frozen 640-byte nominee tied the seed at 16/18 and saved 4.17% of prompt tokens. It scored 36/54 on the fresh panel. On the separate chat panel, field-based retrieval omitted the newer user statement in three cases. The reader consequently used a previous pickup point and arrival time, campsite meeting point, or group thread. This failure calls for measuring whether the current and qualifying evidence reached the reader for each requested field. [Frozen nominee](../../autoresearch/field-product-261203/optimized/freeze.json)

Compact citations were a follow-up after inspecting the primary six-workflow scores. At 1,536 bytes the renderer kept 179 of 193 shortlisted passages in their original order and tied native hybrid on exact actions. At 4,096 it kept all 193 and scored 46/54. On the separate conversational panel all 100 shortlisted witnesses fit at both byte limits. The model inputs were identical at those limits, and compact citations scored two fewer requests than the no-hint verified-quotation format. Changes to the model-visible representation can affect answers even when all retrieved passages fit. [Projection recipe](../../autoresearch/field-product-261203/projection/README.md) · [Conversational same-input check](../../autoresearch/field-product-261203/chat-transfer/cited-4k/results.md)

As a broader retrieval check, we replayed 401 annotated questions across BEAM, LoCoMo, and LongMemEval. On the 312 confirmation questions with a 4 KiB cap, the stand-alone lexical selector supplied every labeled supporting turn on 128 questions. BM25 with the same renderer did so on 152. This test measures evidence coverage and provides no end-to-end public benchmark score for the new writer. [Per-dataset transfer setup and counts](../../autoresearch/field-product-261203/transfer/README.md)

## Engineering decision

Adopt source-first plus hybrid retrieval as the starting configuration for user-stated chat memory. Use the conversational no-hint SDK call for ordinary questions, keep the caller's tool schema in the downstream reader request, and use retained lineage for explicit historical requests. The higher-accuracy Mem0 version-aware result remains the quality target on these workflows. Field hints and short citations remain available for applications with their own validation.

The next architecture experiment is selective resolution of conflicting evidence. Retrieve original turns first. When retrieved statements disagree about a value required for an action, test whether an additional read of the surrounding turns identifies the newer choice or its exceptions. Log the retrieved statements, the evidence supporting the selected value, and whether the tool output used it. Train GEPA and AdaEvolve with exact tool success, supported ordinary answers, and stale-value counts across independent histories. Compare the added quality against tokens and p95 latency over the whole workload. Include assistant-only facts, long gaps, paraphrased corrections, and multi-source requests in held-out conversations.

## Verification and spend

All 594 action comparisons reconciled to the frozen request, evidence, model receipt, and deterministic action grade. The separate conversational transfer scored 112 arm-by-request observations. The 4 KiB conversational citation replay reused all 28 identical inputs. The iteration ledger records $0.077089 in settled charges and $1.578396 held for network failures without final receipts. After all campaign reservations and the prior allowance, $31.751964 is available under the original $50 ceiling. Cognee's last comparable run used the preceding chronological panel. This iteration reran Mem0 on the fresh panel. [Budget and per-run accounting](../../autoresearch/field-product-261203/results.json)
