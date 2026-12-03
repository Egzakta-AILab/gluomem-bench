# Can a second search recover missing evidence?

On eight invented everyday questions, a reader given the top four full-text matches answered six correctly with the required citations. The same reader answered all eight when DeepSeek could direct one more retrieval step. Both extra answers came from finding an event absent from the fixed packet. The extra model call cost a median of about one second per question in this run.

This tests one implication of Hatchery's proposal to let an agent inspect stored history when the first read is insufficient. The experiment isolates a narrow retrieval decision on a shared archive. It does not evaluate any of the three products end to end. [Hatchery article](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory)

## Paired results

| Across eight questions per arm | Fixed top four | Model-directed |
|---|---:|---:|
| Correct choice with required citations | 6/8 | 8/8 |
| Correct choice alone | 6/8 | 8/8 |
| Complete evidence visible on answerable questions | 5/7 | 7/7 |
| Model calls | 8 | 16 |
| Input tokens | 1,924 | 3,491 |
| Output tokens | 120 | 265 |
| Inference cost, USD | 0.00028098 | 0.00050045 |
| Median elapsed time per question, including retrieval and API calls | 0.63 s | 1.58 s |

The fixed reader abstained on both misses. For the pottery bag, its results covered the wire cutter and sponge. Searching again with terms including *kit* surfaced a later entry adding the wooden rib. For the current proof-printing destination, the first packet named the old queue. Reusing its name *Finch* in the search surfaced an update moving proofs to *Larch*. The active reader cited all three packing entries and the current routing instruction respectively.

Both arms handled a personal preference change, a third party's quoted opinion, an appointment described relative to its message date, an equipment alias and replacement date, a procedural checklist, and a question about an unknown workshop preference. The tempting household preference lived in a separate archive. The planner chose four searches, one adjacent-record read and three stops. Only the two searches described above changed a score.

## Design and audit

The questions, answer choices, minimum supporting event IDs, prompts, case order seed and scoring rule were frozen before any inference. Each of two invented settings had fourteen dated utterances. Each question ran once in each condition in shuffled order. The index was SQLite FTS5 with Porter stemming and ranked OR matches. Each request could read only its own setting.

The fixed reader saw up to four hits for the question. The active planner saw the question and the first two hits, without answer options. It could stop, search the same archive with up to six terms, or request the immediately adjacent events around a visible event. Its final packet retained both starting hits and admitted up to two more. Both readers received the same prompt and choices and could cite at most the visible events. The planner could issue only these prepared operations.

Every model call used `deepseek/deepseek-v4.1-flash-1017` through the existing metered OpenRouter route. The experiment used temperature zero, disabled reasoning, a 128-output-token limit, 24 calls and no retries. The recorded charges across 24 successful responses total **$0.00078143**. A cited answer had to match the exact choice, cite every event in a frozen sufficient set and cite only visible events. Extra visible citations were allowed. The unknown case required the unknown choice and zero citations. It contributed to answer accuracy and was excluded from the evidence-availability denominator.

Run `.venv/Scripts/python.exe -B ../tmp/deepseek-suite-50/hatchery-research/run.py summarize` from `gluomem-bench` to reaggregate the recorded responses in the original workspace. That local campaign directory contains `fixture.json`, `preregistration.json`, `run.py`, `once/rows.jsonl` and `once/calls.jsonl`. The frozen manifest includes the fixture and runner SHA-256 hashes. [Published follow-up on bounded history access](MEMORY_COMBINATION_EXPERIMENTS.md)

## Decision

Test one bounded follow-up search against GluoMem's production retriever on held-out users before adopting it. Add an equal-compute baseline with a second reader pass over the original evidence and a cheap deterministic second search. These controls distinguish the benefit of directing retrieval from the benefit of extra compute or a broader lexical query. A production test should measure open-ended task completion, support coverage, abstention and end-to-end latency.

The eight hand-authored multiple-choice questions, two short histories, single model and one run per case establish a mechanism. They cannot estimate how often it pays off for everyday users. The two arms shared the same four-event ceiling, but the active arm consumed more tokens and calls. Each setting had a separate index, so the unknown case tests abstention within a correctly scoped archive and gives no evidence about production access isolation.
