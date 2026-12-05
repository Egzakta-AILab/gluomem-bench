# GluoMem v7 first implementation and measured results

5 December 2026. Local working trees based on GluoMem `58ec3be` and gluomem-bench `020bfff`. This is the first implementation milestone in the [v7 proposal](GLUOMEM_V7_PROPOSAL.md).

The [second iteration](V7_FOCUSED_RECALL_RESULTS.md) tests token-level source selection against this baseline on held-out reader questions and an independent six-language evidence benchmark.

**An agent can now ingest ordinary records, recall a bounded evidence packet and open the specific record behind a quote.** The best document policy in this iteration preserves the existing hybrid frame order. Re-ranking the same candidates by word and character overlap dropped useful cross-language evidence. On the harder image pilot, choosing the citation whose identifier the user actually named mattered more than changing the visual classifier.

## What runs in GluoMem

Ordinary writes already maintain scoped lexical and vector indexes. Transcript recall now searches them, verifies each candidate against the current source and packs verbatim spans alongside the existing v6 materialized layers. This covers existing eligible indexed frames and avoids writing another plaintext copy. It also makes repeated statements by different participants individually citable. If the only candidates are ordinary frames, the packer preserves native ranking and clips the last usable passage on a UTF-8 boundary. Mixed stores retain the evolved v6 selector. [Implementation](https://github.com/Egzakta-AILab/GluoMem/blob/145cd6baa2ee1554c8bee14a7229b313c6b82cf6/gluomem/search/transcript_store.py) · [Witness verification](https://github.com/Egzakta-AILab/GluoMem/blob/145cd6baa2ee1554c8bee14a7229b313c6b82cf6/gluomem/search/sources.py)

The embedded client, sync/async HTTP clients and extended agent tool pack expose the path. The agent can request a byte budget. The host supplies the scope. Each native citation includes the event, source reference, revision, message, participant when known, frame ID and half-open character offsets for both the source and packet. Attributed quotes can be sliced directly from the packet or expanded by frame ID. Physical v6 units, observations and profiles retain their original identifiers. Automatic L0/L1 consolidation, generic media ingestion, background readiness and native historical search remain separate milestones. [Agent tool](https://github.com/Egzakta-AILab/GluoMem/blob/145cd6baa2ee1554c8bee14a7229b313c6b82cf6/gluomem/harnesses/tools.py) · [SDK usage](https://github.com/Egzakta-AILab/GluoMem/blob/145cd6baa2ee1554c8bee14a7229b313c6b82cf6/docs/v6-dual-loop-late-interaction.md)

## Multilingual document retrieval

Two independent SQLite stores each contain 488 source passages, one English version and one Serbian Cyrillic version of the same corpus. The input has 900 aligned question IDs, each available in English, Serbian Cyrillic, Spanish and Arabic. The experiment covers six directions and 5,400 query/source pairs. It uses every question in each chosen direction. Translation and repeat questions share source material. The statistical unit for resampling is the original article. [Belebele dataset](https://huggingface.co/datasets/facebook/belebele) · [Original project](https://github.com/facebookresearch/belebele)

Each cell below is a count out of 900. “In packet” means at least one selected portion of the gold article reaches the caller within 2,048 UTF-8 bytes. Each returned native quote was checked against its original offsets. The frame control packs ranked source prefixes into the same budget. The dense diagnostic scores all 488 passages by exact cosine on the same normalized 256-dimensional TopK mean vectors. It measures the effects of retrieval and ranking separately from packing.

| Query → source | First v7 selector, in packet | Frame control, in packet | Final v7, in packet | Frame top 1 | Dense top 1 | Gold in frame top 32 |
|---|---:|---:|---:|---:|---:|---:|
| English → English | 842 | 868 | 866 | 778 | 587 | 895 |
| Serbian → English | 507 | 618 | 617 | 330 | 399 | 797 |
| Spanish → English | 383 | 571 | 567 | 331 | 541 | 848 |
| Arabic → English | 624 | 642 | 640 | 406 | 390 | 792 |
| English → Serbian | 662 | 680 | 680 | 476 | 467 | 861 |
| Serbian → Serbian | 686 | 686 | 686 | 562 | 427 | 856 |
| **All directions** | **3,704** | **4,065** | **4,056** | **2,883** | **2,811** | **5,049** |

The final packer recovers 352 additional gold articles versus the first design, a paired gain of **6.52 percentage points** with a descriptive 95% article-bootstrap interval of **+5.35 to +7.60**. It trails the plain frame pack by nine hits, or 0.17 points. Prefix overhead, line boundaries and the minimum usable tail affect what fits. This panel informed the choice of packer, so the interval describes this dataset. The v6 campaign used different questions and prebuilt layers. These results do not estimate a v6-to-v7 answer-quality gain. [Question-level receipts](v7_public_path.jsonl.gz) · [Aggregation](v7_public_receipts.py)

Spanish → English makes the next ranking experiment concrete. Exact dense retrieval places the gold article first 541 times versus 331 for native fusion. For English → English, native fusion wins 778 to 587. A global switch to dense retrieval would sacrifice valuable same-language evidence. The useful experiment is to learn when the two rankings disagree, then rerank their union against a token budget. Also measure how much of the relevant passage reaches the reader. Any-part hits can count a passage fragment too short to answer.

## What a reader could answer

A hash-selected panel of 128 distinct original articles contributes one aligned question per article. The four conditions below cover the same 768 directional questions, for **3,072 scored responses**. Each condition uses the pinned Qwen2.5-1.5B-Instruct Q4_K_M checkpoint, llama.cpp build 7786, greedy decoding and the same four numbered choices. The reader passed all four balanced evidence preflight questions. A correct answer gets one point by exact option number. This is a small reproducible reader for comparing packets. Stronger readers may have a different ceiling. [Official Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9)

| Query → source | No evidence | Frame packet | V7 packet | Full gold passage |
|---|---:|---:|---:|---:|
| English → English | 58 | 80 | 82 | 91 |
| Serbian → English | 37 | 44 | 45 | 56 |
| Spanish → English | 40 | 58 | 58 | 76 |
| Arabic → English | 47 | 44 | 51 | 67 |
| English → Serbian | 58 | 58 | 59 | 70 |
| Serbian → Serbian | 37 | 51 | 49 | 57 |
| **Correct out of 768** | **277 (36.1%)** | **335 (43.6%)** | **344 (44.8%)** | **417 (54.3%)** |
| **Mean reader input tokens** | **113.7** | **581.1** | **580.9** | **262.1** |

V7 gains **8.72 percentage points** over no evidence, with a paired 95% article-bootstrap interval of **+2.34 to +14.84 points**. Its **+1.17 points** over the frame control have an interval of **−0.13 to +2.73**. The controls share both source articles and a reader. The no-evidence answers also repeat for identical questions across source languages. Resampling whole articles preserves those dependencies. All v7 packets together averaged 2,046.5 bytes. The gold reader arm used less than half the v7 reader input tokens on average and answered 73 more questions. Targeting the supporting passage is a better next experiment than increasing the default packet budget.

The gold article appeared in 560 of the 768 v7 reader packets. The reader answered 289/560 correctly with such a hit and 55/208 without one. A correct choice without a witness can reflect prior knowledge or guessing. A hit accompanied by a wrong choice can reflect an incomplete span, distracting neighbors or the reader's language ability. Distinguishing those causes requires a gold supporting-span annotation or a blinded sentence-deletion experiment.

An earlier LFM2.5-8B-A1B run with the same two-token forced-digit protocol chose option 1 in 765/768 generations. Even its gold arm scored 36/192, equal to its empty arm. That protocol failed as a reader of evidence. Those rows were excluded from the results above. A four-color evidence preflight now runs before large reader jobs. The failure concerns this decoder/model combination.

## Agent lifecycle and image evidence

The lifecycle panel contains 24 fictional delivery histories with different people, items and locations, run across four shared team namespaces. Each starts with an English commitment, a distractor and a conflicting foreign-scope record. A Serbian revision changes the recipient, location and deadline. **192/192 checks passed** across the first state, recipient, place, time, speaker/item, complete action evidence, source expansion and withdrawal. A mocked embedder deliberately isolates the lifecycle behavior. The shared templates and explicit project names make this a regression panel. Action checks require the necessary fields and correct speaker in the cited evidence. The harness does not execute a delivery or grade generated tool arguments. [Cases and runner](v7_handoffs.py)

For the image experiment, 772 real handwritten digit samples were assembled into 193 composite grayscale pages. Each region was queried in English and Serbian, producing 1,544 queries. A disjoint set of 1,024 examples supplies a fixed nearest-neighbor digit reader. One unused sample remains. The text record contains the register name and a generic description. The digit itself lives only in the pixels. A benchmark host opens the returned image by content hash, verifies the bytes, resolves the named quadrant and reads that crop. The corpus split is by sample and provides no writer-disjoint guarantee. [Dataset origin](https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits) · [Packaged data](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) · [Image harness](v7_image_regions.py)

| Pixel experiment | Result out of 1,544 |
|---|---:|
| Training-set majority digit, with no pixels | 132 |
| Read the neighboring quadrant of the top-ranked page | 151 |
| Top-ranked citation is the requested page | 1,020 |
| Correct answer from the top-ranked page | 1,070 |
| Match the explicitly named register against all returned citations | 1,544 correct pages |
| Correct digit after that identity check | 1,526 |
| Correct digit from the gold crop | 1,526 |

The top-ranked page can contain the same digit by coincidence, which explains why answers exceeded correct page resolutions. Matching the exact identifier already present in the user's request recovered every page within the first packet. The optional second search was never needed here. This supports inspecting citation identity before an agent opens an attachment. Named-file lookup, fixed quadrant language and a digit classifier leave natural image search, spatial reasoning on general documents, speech, video and production attachment authorization unmeasured. [Image receipts](v7_image_regions.jsonl.gz)

## Latency and token cost through the public path

| Warm measurement | Queries | Median | p95 |
|---|---:|---:|---:|
| Embedded SQLite recall, query vectors precomputed | 5,400 | 10.9 ms | 19.4 ms |
| GPU query encoder only, RTX 4080 SUPER | 128 | 76.1 ms | 79.1 ms |
| Embedded SQLite recall with live GPU encoding over a local pipe | 192 | 88.7 ms | 113.1 ms |
| Embedded SQLite recall with live CPU encoding on four PyTorch threads | 96 | 3.17 s | 4.59 s |

The timed SDK path includes live query embedding, native search, source verification and packet construction. Each run has 488 candidate documents per store, one caller and warm weights. The CPU and GPU used different local PyTorch/Transformers installations. CPU used the reference implementation. These timings omit HTTP transport, reader generation, cold start and multi-tenant load. The GPU encoder's least similar live query vector across 128 probes still had cosine 0.99984 to its frozen counterpart. The final code also reproduced all 5,400 stored document packets and both arms' source identities exactly. [Timing receipts](v7_public_path.jsonl.gz)

The 2 KiB cap applies to evidence text. On 192 queries, the full serialized response averaged **1,018.8 tokens**, of which the packet alone averaged **426.8** with the local TopK tokenizer. The new agent option `detail="compact"` averaged **854.6 tokens**, a **16.1%** reduction with identical packets, frame IDs, event IDs, revisions and quote offsets on all 192 comparisons. It omits source offsets and diagnostic metadata available in the full view. Hash-shaped event IDs in this corpus are token-expensive. These tool-response counts use a different tokenizer and payload from the Qwen reader-input counts above. No tool schema or chat envelope is included.

The model can now feed the ordinary frame vector index directly, with a revision-aware fingerprint for pinned checkpoint directories. A smoke test performed real CPU inference on both fresh writes and a recall through the embedded client, then checked the leading cited event. During timing, the pinned CPU Transformers runtime exposed an incompatible mask representation in the v6 encoder. The fix uses the model's supported 2-D padding mask and its existing bidirectional configuration. Both local runtimes completed inference. The full GluoMem suite passed 647 tests, skipped 137 and deselected two. Live PostgreSQL was unavailable. No production deployment was performed.

## What to build and optimize next

1. **Spend the next retrieval experiment on cross-language ranking and shorter evidence.** Run native hybrid, dense-only, reciprocal-rank fusion and a small reranker on the same candidate pool. Score a single source, one supporting span, and selective second-source expansion at 512, 1,024 and 2,048 bytes. The Spanish → English rank disagreement and the gold reader's 262-token average provide concrete baselines. Tune on separate source histories. Freeze a fresh article or meeting panel before promoting the winner.
2. **Make evidence sufficiency the objective for agent tools.** Collect blinded, naturally phrased handoffs and meetings with multiple speakers, corrections, ambiguous recipients, unknown fields, and as-of questions. Score the final tool arguments and required citations, including correct abstention. The handoff fixtures already check whether all four fields arrive. Annotating which individual span supports each field would distinguish a retrieval miss from a reader binding the wrong person.
3. **Give visual and audio evidence a product-level opener.** Start with immutable asset identity, page/region or time interval, the parent event and revision, and the same host scope checks at open time. The page experiment demonstrates the value of looking at every candidate citation before opening an asset. Next use real layouts and naturally described assets without explicit IDs, and timed speaker-attributed multilingual recordings. Compare OCR/transcript-only, a region or clip, and the original with the same answering model.
4. **Use optimizers for different decisions.** Give GEPA reader, query-rewrite and clarification prompts feedback about specific wrong fields, missing citations and unnecessary tokens. Give SkyDiscover bounded candidate fusion and packet-selection code with deterministic replay. Use autoresearch for paired runs, cost and latency tracking, and keep/discard decisions on disjoint histories. Keep source authority, scope, revision and byte-limit checks outside the mutable search space. Promote only when the answer-quality interval, worst-language result and measured latency/token trade-off justify the change. No optimizer was trained on this evaluation.

## Reproduction

1. Fetch the four language JSONLs at the pinned Belebele revision. The reader verifies their SHA-256 digests and exact aligned IDs. Build the raw vector cache with the `encode` stage using TopK-small revision `e54485ebab921f2c18c4d092b3f4c40dcca26781`, 256 dimensions and the model's query/document formatting. The Python encode environment used CUDA and the serving runtime used SQLite. [Pinned data](https://huggingface.co/datasets/facebook/belebele/tree/c8e56b6fb6e58e7000e648ffb8828375ac7c059b) · [Replay script](v7_belebele.py)
2. Run the `replay` stage with `--data DIR --cache DIR/topk.npz --output DIR/replay.jsonl` using the GluoMem checkout on the Python path. All initial writes use the embedded public SDK, with document chunking and extraction disabled. Source references are hashes of article links. Neither question nor answer is included in the indexed text. The configuration's mock slot is overridden by real precomputed vectors. A second native search builds the frame control after each measured recall.
3. Run the [reader](v7_belebele_reader.py) with the same data, `--replay DIR/replay.jsonl --model CHECKPOINT --output DIR/reader.jsonl --count 128`. The article sample and the one question per article are determined by hashes, identically across all six directions. The evaluator starts its own loopback llama.cpp instance and uses four independent, stateless prompting conditions. The oracle receives the full gold article. The packet and frame arms receive at most 2 KiB. Empty, frame and oracle use the same multiple-choice question and option ordering as v7.
4. Run [handoffs](v7_handoffs.py) and [image regions](v7_image_regions.py) with `--output PATH`. The [summary](v7_public_path.json) and [compressed receipts](v7_public_path.jsonl.gz) include the first selector's historical hit per question, native/dense ranks, the final hit, timings, reader predictions and lifecycle checks. The first experimental selector applied the existing evolved lexical/character selector to every frame shortlist, with a reciprocal native-rank floor. Its recorded hit flags remain available for paired analysis.
5. For live timing, pass `--model SNAPSHOT --device cpu --sample 16` to replay. For the GPU SDK run, pass `--device cuda --model SNAPSHOT --encoder-python GPU_PYTHON --sample 32`; the serving process hosts SQLite and communicates with a persistent local encoder. The standalone GPU timing uses `profile --sample 32`. Passing `--wire-tokenizer SNAPSHOT/tokenizer.json --sample 32` to cached replay measures full and compact tool responses and verifies their quote handles.
