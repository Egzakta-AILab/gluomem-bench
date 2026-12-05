# GluoMem v7 iteration 2 · multilingual source selection

The [next iteration](V7_BROAD_ITERATION_RESULTS.md) tests automatic source selection across conversations, multi-hop questions, actions, documents and image regions.

**Use focused recall when the agent expects one current document to answer the question.** On 360 articles held out from reader development, the same local reader answered 1,203 of 2,160 directional questions correctly, up from 1,061. Mean input fell from 579 to 253 tokens. Keeping only the first document from the old ranking gave 1,031 correct. The change that earned its place was selecting the document by token-level similarity. [Frozen protocol](../../autoresearch/loop-261205-1635/protocol.md) · [Individual results](../../autoresearch/loop-261205-1635/receipts.jsonl.gz)

## What changed

The agent can request `memory_recall_transcript(query=..., source_limit=1, max_bytes=2048, detail="compact")`. The host uses its ordinary scoped hybrid index to find up to 32 eligible frames. The encoder generates a query mean for retrieval and token vectors for reranking in one forward pass. Each query token can match its best document token. GluoMem scores the short list against stored int8 document matrices, verifies current source revisions, and returns verbatim text with citation offsets. A source event can contain several messages. The client can expand a citation or request ordinary multi-source recall when it needs additional witnesses. Query language, answer options and gold labels are unavailable to the ranker. [SDK guide](https://github.com/Egzakta-AILab/GluoMem/blob/145cd6baa2ee1554c8bee14a7229b313c6b82cf6/docs/v6-dual-loop-late-interaction.md) · [Search implementation](https://github.com/Egzakta-AILab/GluoMem/blob/145cd6baa2ee1554c8bee14a7229b313c6b82cf6/gluomem/search/hybrid.py)

Token indexing is opt-in on the encoder. SQLite schema 7 and a PostgreSQL migration add a derived table keyed by frame. Older records continue to work. A partially populated shortlist falls back as a whole to the native order. Index rebuilding populates existing frames, and retraction removes their indexed vectors. The default agent call continues to retrieve across source events and materialized memory. A real-model CPU smoke test wrote two records through the ordinary SDK, persisted two matrices, and answered a Spanish location lookup with the English Madrid record. [Projection tests](https://github.com/Egzakta-AILab/GluoMem/blob/145cd6baa2ee1554c8bee14a7229b313c6b82cf6/tests/search/test_focused_frame_recall.py)

## Belebele · retrieval and answers

The two stores contain the same 488 passages in English or Serbian Cyrillic. All 900 question IDs ran in each of six directions. We selected the ranker on every question belonging to 128 development articles, 1,392 directional rows. On a fixed shortlist, native ordering achieved mean reciprocal rank 0.618, dense ordering 0.587, native–dense fusion 0.644, and token MaxSim 0.884. Three further fusion settings ranged from 0.725 to 0.847. MaxSim put the right passage first 1,194 times, compared with 717 for native search. [All seven alternatives](../../autoresearch/loop-261205-1635/selection.json) · [Belebele](https://aclanthology.org/2024.acl-long.44/)

On one question per development article and direction, one source and two shorter sources each gave 384/768 correct. Their mean input costs were 259 and 287 tokens. Two full sources gave 380/768 at 387 tokens. We froze one source using the recorded cost rule before running the remaining reader articles. The control, ranking and packing arms use the same numbered choices, prompt, local Qwen2.5-1.5B-Instruct Q4_K_M and llama.cpp build 7786. Development and confirmation together produced 9,552 scored responses. Translations reuse questions. The 360 confirmation articles are new to the reader experiment and were included in earlier corpus-wide retrieval summaries. [Reader harness](v7_belebele_reader.py) · [Model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9)

| Query → evidence | Current packet, correct / 360 | Native first source | MaxSim first source | Gold in current / focused packet across all 900 |
|---|---:|---:|---:|---:|
| English → English | 253 | 267 | 279 | 866 / 861 |
| Serbian → English | 129 | 126 | 150 | 617 / 737 |
| Spanish → English | 186 | 170 | 219 | 567 / 802 |
| Arabic → English | 164 | 153 | 189 | 640 / 718 |
| English → Serbian | 169 | 170 | 195 | 680 / 780 |
| Serbian → Serbian | 160 | 145 | 171 | 686 / 816 |
| **All** | **1,061 / 2,160** | **1,031 / 2,160** | **1,203 / 2,160** | **4,056 / 4,714 out of 5,400** |

The held-out accuracy gain was **6.57 percentage points**, with a 95% paired article-bootstrap interval of **+4.31 to +8.94**. The gain over native first-source packing was 7.96 points, interval +5.83 to +10.14. The frozen policy passed the prespecified −2-point noninferiority margin and 20% input-token savings threshold. Across individual questions, it gained 303 answers and lost 161. English → English lost five gold-packet hits despite improving reader accuracy. The Serbian → Serbian answer gain was 11/360, with an interval crossing zero. Bootstrap draws keep all six translations of a selected original article together. [Counts and intervals](../../autoresearch/loop-261205-1635/results.json)

Across all 5,400 queries, 351 gold articles never reached the shortlist and 335 reached it but lost the final ranking. On the held-out reader panel the gold source reached the reader 1,898 times. The reader still missed **771** of these. With a different source it answered 76/262 correctly, which can reflect prior knowledge or guessing on four choices. These results identify separate opportunities in candidate generation, selection and reading. They do not establish that every selected quote contains a sufficient answer.

## XQuAD · does the returned quote contain the answer?

We froze the Belebele policy and transferred it to a separately ingested corpus of 240 English XQuAD paragraphs. All 1,190 aligned questions ran in six languages through both SDK paths. A hit requires a citation to the correct paragraph whose character range fully contains an annotated English answer. The harness checks the returned substring against the source. This measures evidence available to an agent. We did not generate or grade XQuAD answers. [Pinned XQuAD dataset](https://github.com/google-deepmind/xquad/tree/7d30520c717524000f0d9d2f9c10a069acd9d285) · [Transfer harness](v7_focus_xquad.py)

| Query language | Gold span in current packet / 1,190 | Gold span in focused packet / 1,190 |
|---|---:|---:|
| English | 1,148 | 1,169 |
| German | 977 | 1,155 |
| Spanish | 844 | 1,145 |
| Arabic | 906 | 1,072 |
| Hindi | 649 | 852 |
| Chinese | 998 | 1,134 |
| **All** | **5,522 / 7,140 (77.3%)** | **6,527 / 7,140 (91.4%)** |

The span gain was 14.08 points, with a 95% paired interval of +12.44 to +15.70 from resampling original English paragraphs. Average packet text fell from 2,047 to 783 bytes. Of the 613 focused misses, 599 selected the wrong paragraph and 14 selected the right paragraph but missed the annotated span. Hindi accounts for 338 misses. These are English evidence and translated questions in a small closed corpus. Large mixed-language indexes and naturally code-switched questions are still open tests.

For the user's question-type goal, English question openings provide a reproducible descriptive slice across the aligned translations. Current → focused span counts were **who** 513 → 615 of 672, **whose** 25 → 28 of 30, **what** 2,498 → 2,908 of 3,222, **where** 199 → 232 of 258, **when** 384 → 477 of 516, **why** 60 → 79 of 90, **which** 237 → 306 of 336, and **how** 601 → 722 of 768. The remaining 1,248 use other openings. This simple grouping yields no separate “whom” sample. Recipient, observer and speaker roles require explicit labels and adversarial role reversals. [Aggregation and opening rule](v7_focus_results.py)

## Serving cost and compatibility

| Paired measurement | Current packet | Focused packet |
|---|---:|---:|
| Live GPU query encoding and embedded agent tool, median / p95 over 192 | 86.8 / 103.0 ms | 90.1 / 104.3 ms |
| Cached embeddings, median / p95 over 342 matched requests | 13.0 / 24.3 ms | 17.2 / 30.2 ms |
| Compact tool JSON, mean tokens over the same 342 | 849 | 216 |
| Reader input including prompt and choices over 2,160 | 579 | 253 |

All 5,400 cached public-tool packets and all 192 live GPU packets matched the frozen experimental text. One warm caller searched 488 documents per store. The GPU measurement includes local encoder-process communication, SQLite, MaxSim, source verification and tool dispatch. Focused lookup preceded control within each pair. Other local evaluation work overlapped the timing run. These are indicative measurements. HTTP transport, generation, cold load and production concurrency require separate timings. Tool JSON tokens use the retrieval model's tokenizer. Reader input is measured by the Qwen server. Indexed payloads totaled 11,726,762 bytes for English and 21,550,886 for Serbian, about 24.0 kB and 44.2 kB per source. SQLite file overhead is additional. [Public path harness](v7_focus_public.py)

The default path again passed all 192 authored handoff checks. On the existing 1,544 image-region queries, matching a named register to a citation found all 1,544 pages and read 1,526 digits correctly. The first-page shortcut read 1,070 correctly. The image test uses actual digit pixels, a fixed region layout and a host reader. Audio and video were outside this run. SQLite exercised the new storage end to end. PostgreSQL migration SQL was rendered in both directions. Live PostgreSQL was unavailable locally. [Previous multimedia and handoff experiment](V7_PUBLIC_PATH_RESULTS.md)

## Next experiment

1. **Teach the agent when to open another source.** Mix one-source controls with independently authored two-source handoffs, superseded appointments, delegated actions, ambiguous identities, and unanswerable requests. Label actor, recipient, time, current revision and the minimum set of supporting spans. Measure all required evidence, answer accuracy, correct abstention, tool calls, and total tokens. Compare always-one, ordinary recall, and an agent that can expand or ask for a second witness. Use GEPA on development trajectories only after each failure has a distinguishable cause.
2. **Separate retrieval failures from reader failures.** Replay the 771 gold-source reader misses with full gold text and two different reader sizes, then compare answers and citations on unseen articles. For Hindi query retrieval, log gold presence before reranking, benchmark a multilingual dense retriever on the same documents, and measure the benefit and latency of widening the shortlist. Use an article-disjoint development split for any new tuning.
3. **Extend the evidence interface to media.** Pair an image region or timestamped audio/video segment with the message that names it. Include unchanged text with swapped media, changed speaker, similar filenames and conflicting dates. Score exact asset and region/time interval, role, answer, latency and tokens together. Once this mixed evaluation is stable, use bounded autoresearch or SkyDiscover on candidate counts, ranking and packet budgets. Preserve an untouched collection for the final comparison. [Research basis](V7_RANKING_SOURCES.md) · [Wider v7 roadmap](GLUOMEM_V7_PROPOSAL.md)

## Reproduction

The working trees start at GluoMem `58ec3be` and gluomem-bench `020bfff`, plus the preceding local v7 changes. The Belebele source inputs and native replay are the same as the first v7 experiment. Use its directions and checkpoints, including TopK-small revision `e54485ebab921f2c18c4d092b3f4c40dcca26781` at 256 dimensions. Set `PYTHONPATH` to the GluoMem checkout. The scripts expose their required paths through `--help`. [Original setup](V7_PUBLIC_PATH_RESULTS.md)

1. With the previous `verified_final.jsonl` as `--replay`, run `v7_focus.py encode`, `rank`, and `develop` in order. Run `reader --split dev`, `freeze` against those predictions, then `reader --split eval`.
2. Use `v7_focus_public.py` with the original mean-vector cache, token archive, frozen ranking and selection for a full replay. Add `--encoder-python GPU_PYTHON --sample 32` for the live paired panel. Use `OPENBLAS_NUM_THREADS=1` for CPU scoring.
3. Supply the pinned upstream XQuAD ZIP to `v7_focus_xquad.py encode`, then `replay`. Run the prior `v7_handoffs.py` and `v7_image_regions.py` controls. Run `v7_focus_results.py --data REPLAY_DIR --output RUN_DIR` using the filenames in the aggregation script. The run directory contains the frozen selection, paired measurements and compact per-question receipts without copyrighted passage text. [Run artifacts](../../autoresearch/loop-261205-1635/) · [Previous experiment](V7_PUBLIC_PATH_RESULTS.md)
