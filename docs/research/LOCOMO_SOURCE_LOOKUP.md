# Verified source lookup on the 150 LoCoMo questions

Standard GluoMem scored **62/150**. The first source-enabled replay scored **60/150**. An exploratory follow-up restored frame recording times that the first renderer had omitted and returned to **62/150**, with two gains and two losses against standard GluoMem. All three variants selected the same frames. The follow-up repaired a demonstrated date loss. This conversation showed no net accuracy gain over standard rendering.

## Matched setup

The replay used the original 150 ordered LoCoMo `conv-47` questions, references, category labels, and frozen role-adapted GluoMem store. The SQLite WAL was empty. The replay copied the database before opening it, verified the copy by SHA-256, and verified the original's hash again after retrieval. The previous tool results and competitor runs were left in place. [Original matched run](DEEPSEEK_LOCOMO_COMPARISON.md)

Current GluoMem code reproduced all 150 historical baseline evidence packets byte for byte. Enabling `include_sources=True` kept the same frame IDs in the same order on every question. The packets can add one witness-checked excerpt per eligible frame, along with discrete source and event dates. The evidence used here came from the original approved store. There was no new ingestion or source search beyond the selected frames. The historical write recorded 31 envelopes and 689 turns, of which seven envelopes had been scrubbed. That left 484 retained plaintext turns. The source loader could show excerpts only when the original content was still retained and passed verification.

The source-enabled arm delivered 1,247 excerpts, a median of nine per question. Median evidence size rose from 875 to 2,457 bytes. All 150 packets contained at least one verified excerpt and fit within 8,192 bytes. The common reader and yes/no judge used the original prompts, published reference answers, DeepSeek V4.1 Flash 1017, temperature zero, a route that denies data collection, and output limits of 512 and 256 tokens. Local MiniLM, the top-ten frame limit and whole-line packing were shared with the original experiment.

The replay measures the full renderer change, including date labels and source excerpts. The earlier and new reader calls ran at different times. On a fixed 32-question control with repeated byte-identical standard evidence, scores agreed on all 32 while response text varied on 13. That control measures one repeat of the standard arm. All questions concern one public benchmark conversation, and the same judge model scored both arms. [Repeatability control](LOCOMO_STANDARD_READER_CONTROL.md)

## First replay results

| Type | Questions | Standard | Verified source renderer, before fallback fix | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Multi-hop | 20 | 4 | 5 | 1 | 0 |
| Open-ended | 13 | 3 | 3 | 0 | 0 |
| Single-hop | 83 | 49 | 49 | 1 | 1 |
| Temporal | 34 | 6 | 3 | 1 | 4 |
| Total | 150 | 62 | 60 | 3 | 5 |

Both arms answered correctly on 57 questions and missed 85. All 150 answers in the new arm received valid scores. Archived Mem0 and Cognee results remain 118/150 and 89/150 respectively, from the original comparison. [Original three-system results](DEEPSEEK_LOCOMO_COMPARISON.md)

| Stage | Standard calls | Standard input / output | Standard USD | Source replay calls | Source replay input / output | Source replay USD |
|---|---:|---:|---:|---:|---:|---:|
| Write, reused | 594 | 755,209 / 130,607 | $0.128035 | 0 new | 0 / 0 new | $0 new |
| Reader | 150 | 59,735 / 3,158 | $0.008796 | 150 | 131,203 / 3,392 | $0.017451 |
| Judge | 150 | 12,308 / 300 | $0.001551 | 150 | 12,549 / 300 | $0.001581 |

The new run spent **$0.019033 on 300 settled calls**, with $0.019178 charged against the rounded budget ledger and zero unsettled reservations. The shared write took 17.08 minutes. Median and p95 retrieval-plus-reader latency were 0.714 s and 1.642 s in the original run, and 0.770 s and 1.531 s in this replay. Median retrieval was 0.040 s and 0.034 s respectively. The replay timed local retrieval during offline packet preparation. Median and p95 replay judge latency were 0.518 s and 0.955 s. The original raw results do not contain judge-only timing. [Aggregate and paired question IDs](locomo-source-lookup-measurements.json)

## What changed in the packet

- **A relative date resolved correctly.** On question 23, standard GluoMem placed “next month” beside the normalized July event date. The reader answered August. The replay supplied the June observation date separately, and the reader answered July 2022.
- **A fallback date disappeared.** On question 15, standard GluoMem dated the claim about a month of playing Civilization VI to April 29. The replay supplied the same claim without a date because there was no verified witness and no event date. The reader abstained and lost credit. The renderer used in this run dropped 239 fallback dates on source-less frame lines across 104 packets.
- **Some missing evidence remained missing.** On question 9, both readers supplied one of the three required dog names. A witness attached to an already selected frame does not expand the frame candidate pool.

## Exploratory follow-up with fallback dates

After inspecting the first replay, the renderer gained a `[frame recorded …]` label for undated frames without a verified source observation time. The label identifies the stored frame time. The follow-up protocol fixed this change before rerunning any questions. Offline comparison confirmed 239 labels added to 104 packets. Removing those labels restored every first-arm source packet byte for byte. The other 46 packets reused their first-arm predictions and scores. No packet exceeded the evidence cap. [Frozen follow-up protocol](LOCOMO_FALLBACK_REPLAY_PROTOCOL.md)

| Type | Standard | First source replay | Source replay with fallback |
|---|---:|---:|---:|
| Multi-hop | 4/20 | 5/20 | 4/20 |
| Open-ended | 3/13 | 3/13 | 3/13 |
| Single-hop | 49/83 | 49/83 | 50/83 |
| Temporal | 6/34 | 3/34 | 5/34 |
| Total | 62/150 | 60/150 | 62/150 |

The follow-up gained three and lost one against the first source replay. Against standard GluoMem, it gained two, lost two, agreed on 60 correct answers, and shared 86 misses. All questions received a valid score. For question 15, the restored April 29 date supported the answer of late March 2022, recovering the behavior in the original packet. Question 23 retained the correct July answer. Question 9 still returned only one of the three requested names. [Follow-up measurements](locomo-fallback-replay-measurements.json)

The fresh 104 reader calls used 88,404 input and 2,179 output tokens for $0.010560. The 104 judge calls used 8,496 input and 208 output tokens for $0.001114. The provider billed **$0.011674** in total for the follow-up. The rounded ledger charged $0.011771 with zero unsettled reservations. Median and p95 retrieval-plus-reader latency on the changed packets were 0.789 s and 1.645 s. Median and p95 judge latency were 0.575 s and 1.617 s. These fresh latency figures exclude the 46 carried-forward rows. The same historical write supplied every packet.

The fallback follow-up used one renderer change on the original development conversation after inspection. It addresses the demonstrated loss of useful dates. The scores leave open whether the updated rendering helps on new histories.

## Reproduction

Run `locomo-source-replay.py prepare` with the benchmark virtual environment to make and verify the initial replay inputs. In the current renderer, first-arm reproduction omits only the new bracketed frame recording times. Use `--post-fix` to select the follow-up arm. The `live` step writes a once-only marker before the first provider call. Each request must fit a 48 KiB serialized message bound and uses a $0.025 reservation in the shared ledger. Unsettled reservations count against the $0.25 first-arm slice, the $0.21 follow-up slice, and the prior campaign's shared ceiling. Use `summarize` for an offline comparison against the previous saved results. The package depends on the original campaign files under `tmp/deepseek-suite-50`. [Replay script](locomo-source-replay.py)
