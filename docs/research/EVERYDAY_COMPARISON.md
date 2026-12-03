# Matched everyday-memory pilot

**Mem0, Cognee and GluoMem with verified source lookup scored 16/16. Standard GluoMem and GluoMem with a bounded follow-up scored 15/16.** Verified source rendering recovered one historical answer relative to standard GluoMem on the same written stores. Mem0 had the lowest measured write cost and write time. The follow-up arm added calls and lost the recovered answer.

Two invented users each supplied a complete six-session history. The histories cover a birthday picnic and a craft workshop. Each history ends before its eight tasks. The tasks apply corrections, recover old plans, respect remembered constraints, retrieve incidental details, combine facts, and handle questions outside the available record. The two scope probes ask for information that appears in the other user's history. Each system queried a fresh, separate store for each user. This checks behavior with isolated stores, while same-store authorization, deletion and concurrent-policy behavior require separate tests.

The 12 sessions, 26 turns, 16 task questions, exact-letter labels and support references were frozen before the first provider result. The label and reference fields are available to the offline scorer only. The reader gets the dated question and up to 10 retrieved units within an 8,192-byte whole-line prefix. A correct answer is exactly the expected letter after trimming and case normalization. Malformed, failed and missing responses score zero. [Frozen corpus](everyday-comparison/corpus.json)

## Conditions

- **GluoMem** writes through the normal SourceEvent extraction and consolidation path and reads the standard GluoMem benchmark packet.
- **GluoMem with source lookup** reads the same written stores. It can present a source witness for a retrieved frame and label its observation time separately from its event time. A retained, verified, eligible witness must exist. The arm tests the opt-in benchmark rendering as a bundle.
- **GluoMem with follow-up** adds one bounded planner call and can make one more retrieval from the same store. The planner sees the original request and its first capped packet. Both retrievals share the final answer limits. [Frozen follow-up protocol](everyday-comparison/ACTIVE_PROTOCOL.md)
- **Mem0** uses local Mem0 2.2.1 with inference and local Qdrant storage. The harness passes timestamped role-preserving turns, writes sessions in order and uses native `Memory.search` scoped by user.
- **Cognee** uses local Cognee 1.6.5 in its own worker environment, with its LanceDB/Ladybug stores and native graph evidence search. The benchmark worker submits timestamped session documents. Its LLM and embedding requests use the shared loopback gateway.

All arms used DeepSeek V4.1 Flash 1017 through OpenRouter for paid calls, at temperature zero with reasoning disabled. The route denied data collection, capped prompt and completion prices at $0.30 and $1.20 per million tokens, and disallowed billable per-request routing. Retrieval and graph embedding used the shared local MiniLM encoder. Answer generation was limited to 512 tokens and charged separately from memory writes. The follow-up planner was limited to 128 tokens. Scoring needed no judge calls. Internal write schemas, chunk policies and storage differ by product.

The ledger reserved the worst-case provider amount before each authorized call and recorded the provider usage receipt afterward. The study budget includes settled usage and new unsettled reservations. Previous campaigns' commitments also count against the shared ledger's global ceiling. Read latencies include local retrieval and provider round-trips. The elapsed write time can include lazy model loading and worker startup. These measurements describe this Windows host. GluoMem's two optional read arms reuse its measured write cost.

## Accuracy and latency

| System | Kestrel | Marigold | Scored responses | Write time, both histories | Median read | p95 read | p95 excluding first read per history |
|---|---:|---:|---:|---:|---:|---:|---:|
| GluoMem | 8/8 | 7/8 | 16/16 | 109.55 s | 0.490 s | 0.911 s | 0.911 s |
| GluoMem with source lookup | 8/8 | 8/8 | 16/16 | Shared | 0.548 s | 4.800 s | 0.771 s |
| GluoMem with follow-up | 8/8 | 7/8 | 16/16 | Shared | 1.784 s | 13.323 s | 13.323 s |
| Mem0 | 8/8 | 8/8 | 16/16 | 30.11 s | 0.624 s | 1.247 s | 1.247 s |
| Cognee | 8/8 | 8/8 | 16/16 | 86.26 s | 0.613 s | 1.254 s | 1.254 s |

Every arm answered both unknowns and both scope probes correctly. In the one discordant task, the user asked for the **original** workshop room (`m02`). Standard GluoMem returned the wrong option even though its packet contained “The workshop moved from Cedar 2 to Fern 4.” The verified-source packet included that same claim and a dated user excerpt, and the reader selected Cedar 2. The lookup arm showed at least one verified source in all 16 packets, with 152 rendered source lines. The relevant proposition was already visible in the baseline, so this result measures a packet presentation effect.

The follow-up planner stopped 13 times and searched again three times. It reformulated both scope requests and the original-room request. The latter retained the supporting sentence after the merge, and the reader chose the wrong option again. The extra search earned no correct answers over verified source lookup. The slowest request spent 12.76 s in its planner call and 0.008 s in the additional local search. The lookup-only arm's first request for each history took 4.15–4.30 s inside retrieval, including lazy initialization. With 16 requests and nearest-rank percentiles, p95 is the maximum. [Per-task evidence and timings](everyday-comparison/measurements.json)

## Paid usage

| System | Write calls | Write input / output tokens | Write USD | Read calls | Read input / output tokens | Read USD |
|---|---:|---:|---:|---:|---:|---:|
| GluoMem | 59 | 52,932 / 12,177 | $0.010554 | 16 | 7,161 / 32 | $0.000934 |
| GluoMem with source lookup | Shared | Shared | Shared | 16 | 16,483 / 32 | $0.001788 |
| GluoMem with follow-up | Shared | Shared | Shared | 32 | 32,624 / 142 | $0.004542 |
| Mem0 | 12 | 100,292 / 1,695 | $0.002905 | 16 | 8,936 / 32 | $0.001256 |
| Cognee | 26 | 24,101 / 6,581 | $0.004171 | 16 | 26,914 / 32 | $0.003016 |

The three written systems and five read arms used **$0.02916589 across 193 settled calls** in provider receipts, including planner calls. The ledger's per-call rounding gave $0.029260 and no outstanding study reservations. There were zero failed or malformed reader results and zero failed plans in the measured run. A Mem0 transport preflight failed before reaching the ledger because the package chose an environment-configured external endpoint instead of the local gateway. The host could not resolve the endpoint. The measured run removed the environment variable from Mem0's process and ran through the gateway. It used a fresh store and incurred the only Mem0 provider calls for that history.

## Limits

The GluoMem read arms shared stores frozen before the final participant and per-message date changes to the writer prompt. They also ran before the frame-date fallback added during the larger LoCoMo replay. The 16/16 score applies to the measured lookup renderer and those frozen stores. [LoCoMo fallback replay](LOCOMO_SOURCE_LOOKUP.md)

Two short invented histories and 16 forced-choice requests leave little room to measure differences. The options cue what to look for and the two scope probes cover isolated stores. Open-ended synthesis, actual task completion, correction after answering, source withdrawal, long retention and live access control fall outside this pilot. The prior LongMemEval and LoCoMo scores concern different material and protocols. [Prior LoCoMo study](DEEPSEEK_LOCOMO_COMPARISON.md) · [Prior LongMemEval study](DEEPSEEK_LONGMEMEVAL_COMPARISON.md)

## Reproduction

From the enclosing workspace, use the benchmark virtual environment to run `python -B gluomem-bench/docs/research/everyday-comparison/run.py SYSTEM HISTORY`, where the systems are `gluomem`, `lookup`, `active`, `mem0` and `cognee`, and the histories are `kestrel` and `marigold`. Run each pair once in a fresh artifact directory. Run baseline GluoMem before its other read arms. The runner requires the prior native adapter, pinned embedding cache and isolated Cognee worker under the paths used by the [native LoCoMo comparison](DEEPSEEK_LOCOMO_COMPARISON.md). The [offline summarizer](everyday-comparison/summarize.py) computes scores, token and call totals, nearest-rank p95 and median latency from the shared ledger and saved response artifacts. [Runner](everyday-comparison/run.py)
