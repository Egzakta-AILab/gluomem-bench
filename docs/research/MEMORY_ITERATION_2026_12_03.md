# GluoMem memory iteration, December 3, 2026

Two changes to the default SQLite retrieval path improved independently authored recall cases. A new source-search option recovered more annotated evidence in a retained 150-question LoCoMo conversation, while end-to-end answers stayed at 64/150. A Terra-guided writer scored higher on independent claim extraction, then tied the shipped writer in two small multi-session stores. The alternative writer and source-search option are available for evaluation. [Results, tokens, latency and costs](memory-iteration-2026-12-03-results.json)

## Product changes and transfer tests

| Change | Before | After | Scope |
|---|---:|---:|---|
| Fill an underfilled lexical lane with partial matches, preserving strict-match order | 4/9 exact original sources in the first three results | 9/9 | Real embedded SDK and SQLite, fresh synthetic histories, deterministic hash embedding, reranking disabled |
| Apply explicit SQLite event-time eligibility before limiting lexical and vector candidates | 1/4 exact original sources in the first three results | 4/4 | Same SDK. All four already succeeded with ten slots. Unbounded lexical rankings stayed the same in this comparison. |
| Let a verified original passage nominate a frame when the summary misses the query | 79/150 questions with at least one annotated turn in the final packet | 83/150 | Optional source search on the frozen LoCoMo store. All annotated turns appeared for 64 questions before and 69 after. |

The lexical comparison includes three controls whose gold source kept rank one. An unanswerable request still returned distractors. Median of per-case median SDK latency across the ten lexical cases went from 0.670 to 0.742 ms at three slots. This local test used small SQLite stores. The early date filtering covers SQLite full-text, substring and vector paths. PostgreSQL, custom stores and graph bridge candidates retain their existing date behavior.

To try the source search, enable `search.source_lexical_enabled`. It examines at most the 2,048 latest verified provenance rows within the scope and verifies at most 128 matched candidates. Original event text, hash, offsets, revision, retraction, frame eligibility and scope must agree. An absent or scrubbed source cannot produce a witness. The bounds can miss older evidence in long-lived stores. [Source lookup](https://github.com/UkisAI-Egzakta/GluoMem/blob/4f210b825b80825454ff908bbfbe2328acae476c/gluomem/search/sources.py) · [Fusion](https://github.com/UkisAI-Egzakta/GluoMem/blob/4f210b825b80825454ff908bbfbe2328acae476c/gluomem/search/hybrid.py)

## What the live reader could answer

The challenge contained 16 invented everyday requests across four independent project families. All five conditions used the same DeepSeek V4.1 Flash reader through OpenRouter. The first reviewer and a separate GPT-6.1 Terra review assessed completeness, appropriate use of memory and support from cited evidence. Arm labels were hidden. They agreed on all 80 responses. Evidence and answer style could still offer clues about the arm.

| Evidence given to DeepSeek | Strict replay score | Answer substantively correct and supported |
|---|---:|---:|
| Incumbent policy | 5/16 | 6/16 |
| Selected sweep policy | 6/16 | 7/16 |
| Raw source archive | 6/16 | 13/16 |
| No memory | 4/16 | 4/16 |
| Evaluator-selected original sources | 6/16 | 16/16 |

For a question about two project rooms, the incumbent had found both source candidates but packed the room for only one project. The archive reader recovered the rooms and their owners. It also correctly answered in different words or languages on other cases that exact matching failed. Its three genuine misses involved an absent maintenance announcement, an absent historical address and an address correction without its corroborating source. Exact scoring remains useful for controlled replay. Optimizing it alone would have obscured the gap between these readers.

## Frozen LoCoMo product comparison

Both product arms used the same copied store, question order within each pair randomized by arm, original reader and judge prompts, DeepSeek model, 8,192-byte packet limit and 150 published questions about one conversation. Both answers and both judge calls were freshly generated for every question. Of the contemporaneous baseline packets, 147 matched the historical archive byte for byte. Scoring used the contemporaneous pair throughout.

| Arm | Correct | Multi-hop | Open-ended | Single-hop | Temporal | Median ask | P95 ask | Reader plus judge tokens | OpenRouter receipt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Existing retrieval with verified excerpts | 64/150 | 4 | 4 | 50 | 6 | 730 ms | 1,734 ms | 151,526 | $0.020608 |
| Source passage can also nominate its frame | 64/150 | 5 | 3 | 50 | 6 | 768 ms | 1,625 ms | 156,752 | $0.020864 |

The challenger gained five questions and lost five. Median retrieval alone increased from 32.9 to 35.4 ms. The paired trial used eight concurrent workers. These timings include provider variance and exclude judging from ask latency. The optional source lane is not promoted on this evidence. The earlier matched Mem0 and Cognee results were 118/150 and 89/150 on this conversation. Those systems were not rerun in this iteration. [Earlier comparison](DEEPSEEK_LOCOMO_COMPARISON.md)

The evidence inventory localizes the limit. Of 203 annotated question–turn references, 202 existed in the original dataset, 163 still had exact plaintext in the retained source payloads, and 126 had any eligible active frame with a verified witness. Only 83 of those 126 had an exact query-token overlap with a verified span. The final product packets contained 91 annotated references before and 96 after. The final packet also receives evidence from the other retrieval lanes.

We ran a separate whole-turn diagnostic on the same 150 questions. A conservative rule excluded a whole turn when it was linked to ineligible or expired provenance. It left 356 of 484 intact plaintext turns available. Lexical BM25 over that subset scored **34/150**. Supplying annotated turns from the same subset scored **46/150**. The latter had eligible evidence for only 71 questions, scoring 46/71 there and 0/79 when the packet was empty. These two arms have a stricter whole-turn eligibility rule than product retrieval and cannot establish an absolute product ceiling. They show why copying the small synthetic archive result directly into the product would be premature.

## Writer and retrieval optimization

GEPA used DeepSeek for extraction and direct OpenAI Terra for reflection. The seed signature scored 0.654 on nine development cases, the hand revision 0.630 and the GEPA candidate 1.000. The shipped DSPy artifact differed from the seed, so we also ran it on the same 12 new synthetic transfer cases. Mean extraction scores were **0.900 shipped, 0.867 seed, 0.983 manual and 1.000 GEPA**. The transfer included owner separation, uncertainty, negation and three sources without a durable assertion. None of those sources entered reflection.

The actual product writes tell a narrower story. On two multi-session histories, both shipped and GEPA writers returned all four queried facts in first position with the correct speaker and date. Both cited the correction session for changed facts and the original evidence for reaffirmed facts. Neither proved better at surfacing the most recent reaffirmation. The tested opt-in profile retains the shipped consolidation artifact and pins both artifacts by hash. [Use the GEPA writer](https://github.com/UkisAI-Egzakta/GluoMem/blob/4f210b825b80825454ff908bbfbe2328acae476c/artifacts/dspy-gepa-writer/README.md)

SkyDiscover AdaEvolve evaluated eight distinct live Terra proposals. Training fitness increased from 0.443 to 0.585, while development task success decreased from **5/16 to 4/16**. The earlier free sweep scored 6/16. The eight-proposal result does not justify adopting the candidate or expanding search on the same objective.

## Cost and validation

The iteration used **1,409 model requests, 688,281 input tokens and 56,119 output tokens**. DeepSeek's OpenRouter receipts totaled **$0.103912**. Terra's standard-price estimate from actual token usage was **$0.051371**. The combined estimated cost was **$0.155283**. The shared ledger debited **$0.271924** using conservative OpenAI rate ceilings. The $50 campaign had **$37.403556** remaining after all new calls settled, the prior $2 allowance and $7.56 in outstanding holds from earlier jobs. All new runs had zero outstanding holds.

107 product tests passed across search, embedded and HTTP clients, lifecycle, and SQLite source fences. The benchmark verification passed 66 tests with one optional integration skipped in its main environment. The paid discovery run used the isolated SkyDiscover installation.

The next experiment should test semantic search over **explicitly retainable, independently revocable source passages**. Measure whether the right passage was available at write time, remained eligible at query time, reached candidates, survived packing, and supported an answer. Exercise correction, forgetting and shared-workspace scope alongside retrieval quality. Use fresh users and histories to decide whether the improvement transfers.
