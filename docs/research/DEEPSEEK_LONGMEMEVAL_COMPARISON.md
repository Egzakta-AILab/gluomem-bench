# GluoMem, Mem0 and Cognee on the same four histories

Three LongMemEval S histories contain 44–54 sessions each. The oracle history contains one relevant session. Each history has one published question. All four were previously selected as GluoMem development cases. The broader 2,540-question raw-turn benchmark uses a different GluoMem configuration.

| System | Correct / 4 | Scored | Input tokens | Output tokens | API receipts, USD | Model calls | Sum of history times | Median search + answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GluoMem | 4/4 | 4 | 4,791,371 | 779,000 | $0.877340 | 2,939 | 93.49 min | 1.11 s |
| Mem0 | 3/4 | 4 | 1,836,527 | 76,036 | $0.121891 | 174 | 10.66 min | 0.55 s |
| Cognee | 3/4 | 4 | 3,799,806 | 1,538,763 | $0.950391 | 3,306 | 466.90 min | 5.06 s |

## Per-question results

‘Write’ includes native ingestion. ‘Ask’ measures retrieval and answer generation. ‘Total’ also includes the judge and local overhead. GluoMem’s preference case combines the original and resumed write intervals. Independent histories ran concurrently. Summed history times represent work across histories.

| Question | Sessions | System | Outcome | Input tokens | Output tokens | API USD | Write s | Ask s | Total s |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| Playlist count | 1 | GluoMem | Correct | 14,408 | 3,315 | $0.003678 | 26.37 | 1.41 | 28.52 |
| Playlist count | 1 | Mem0 | Correct | 12,340 | 820 | $0.000794 | 14.40 | 0.48 | 15.50 |
| Playlist count | 1 | Cognee | Correct | 38,868 | 13,241 | $0.009017 | 131.85 | 2.33 | 135.21 |
| Births across sessions | 54 | GluoMem | Correct | 2,255,162 | 348,489 | $0.400802 | 2450.17 | 1.70 | 2452.94 |
| Births across sessions | 54 | Mem0 | Correct | 640,053 | 26,947 | $0.040300 | 219.64 | 0.86 | 221.47 |
| Births across sessions | 54 | Cognee | Incorrect | 1,232,138 | 512,345 | $0.314978 | 8893.18 | 8.14 | 8909.40 |
| Guitar upgrade preference | 49 | GluoMem | Correct | 1,365,270 | 217,833 | $0.256144 | 1627.63 | 0.82 | 1628.96 |
| Guitar upgrade preference | 49 | Mem0 | Incorrect | 609,688 | 24,561 | $0.038947 | 210.88 | 0.63 | 212.10 |
| Guitar upgrade preference | 49 | Cognee | Correct | 1,260,941 | 499,811 | $0.305777 | 9226.63 | 7.79 | 9241.36 |
| Days since herb harvest | 44 | GluoMem | Correct | 1,156,531 | 209,363 | $0.216715 | 1497.51 | 0.42 | 1499.00 |
| Days since herb harvest | 44 | Mem0 | Correct | 574,446 | 23,708 | $0.041850 | 189.51 | 0.45 | 190.37 |
| Days since herb harvest | 44 | Cognee | Correct | 1,267,859 | 513,366 | $0.320620 | 9725.21 | 2.05 | 9727.78 |

## Cognee full-history coverage

| Question | Sessions added | Sessions with completed graphs | Question scored |
|---|---:|---:|---|
| Playlist count | 1/1 | 1/1 | Yes |
| Births across sessions | 54/54 | 54/54 | Yes |
| Guitar upgrade preference | 49/49 | 49/49 | Yes |
| Days since herb harvest | 44/44 | 44/44 | Yes |

Cognee completed every session for Births across sessions. The SDK reported 1 dropped timestamp-to-timestamp edges and 0 ignored duplicate extracted node IDs. The adapter initially stopped before search. After verifying the exact source bytes and completed graph status for every session, a new native process opened the same store for search and scoring. The measured query latency includes a cold local encoder. The write time includes all indexing attempts through that diagnostic stop.

Cognee completed every session for Guitar upgrade preference. The SDK reported 0 dropped timestamp-to-timestamp edges and 1 ignored duplicate extracted node IDs. The adapter initially stopped before search. After verifying the exact source bytes and completed graph status for every session, a new native process opened the same store for search and scoring. The measured query latency includes a cold local encoder. The write time includes all indexing attempts through that diagnostic stop.

## Where the API spend went

| System | Stage | Requests | Receipts | Input tokens | Output tokens | API USD |
|---|---|---:|---:|---:|---:|---:|
| GluoMem | write | 2,931 | 2,930 | 4,788,638 | 778,804 | $0.876914 |
| GluoMem | reader | 4 | 4 | 1,919 | 188 | $0.000347 |
| GluoMem | judge | 4 | 4 | 814 | 8 | $0.000079 |
| Mem0 | write | 166 | 166 | 1,833,095 | 75,938 | $0.121424 |
| Mem0 | reader | 4 | 4 | 2,716 | 90 | $0.000336 |
| Mem0 | judge | 4 | 4 | 716 | 8 | $0.000131 |
| Cognee | write | 3,298 | 3,297 | 3,790,840 | 1,538,604 | $0.949879 |
| Cognee | reader | 4 | 4 | 8,190 | 151 | $0.000417 |
| Cognee | judge | 4 | 4 | 776 | 8 | $0.000095 |

## Same questions with the distractor sessions removed

For the three long cases, each system also started a separate fresh store with only the published supporting sessions. This preserves the original S messages, dates, question clock, and rubric. Session selection is privileged information. These nine diagnostic runs are accounted separately from the main comparison.

| Question | Sessions | System | Outcome | Input tokens | Output tokens | API USD | Total s |
|---|---:|---|---|---:|---:|---:|---:|
| Births across sessions | 4 | GluoMem | Correct | 57,320 | 9,824 | $0.010476 | 80.96 |
| Births across sessions | 4 | Mem0 | Correct | 46,364 | 1,847 | $0.005363 | 18.85 |
| Births across sessions | 4 | Cognee | Incorrect | 113,210 | 30,459 | $0.020234 | 292.35 |
| Guitar upgrade preference | 1 | GluoMem | Correct | 27,594 | 6,360 | $0.005012 | 57.60 |
| Guitar upgrade preference | 1 | Mem0 | Correct | 12,407 | 750 | $0.000378 | 14.87 |
| Guitar upgrade preference | 1 | Cognee | Correct | 37,176 | 13,273 | $0.009253 | 112.27 |
| Days since herb harvest | 1 | GluoMem | Correct | 21,295 | 4,694 | $0.004180 | 53.86 |
| Days since herb harvest | 1 | Mem0 | Correct | 12,196 | 854 | $0.000644 | 14.10 |
| Days since herb harvest | 1 | Cognee | Correct | 36,150 | 16,276 | $0.009872 | 151.81 |

## Failure analysis

On the guitar-upgrade question, Mem0 wrote a memory comparing the two guitars’ neck construction, weight, and tone. Its top ten returned the upgrade intention alongside unrelated clothing and food memories. The detailed comparison never reached the reader. All 1,850 bytes returned by search fit the reader budget. The reader abstained and the judge marked the answer incorrect. GluoMem supplied the preference and specific neck and tone details, and the reader gave a personalized answer.

All three systems answered the guitar question correctly when given its one supporting session alone. On the births question, Cognee counted three of five even with all four supporting sessions available. Its full 7,946-byte retrieved context reached the reader. That context established three births, referred to a fourth person on a birthday calendar, and omitted the fifth person’s name. Both GluoMem and Mem0 answered five on the supporting-session control.

GluoMem had one operational failure on that history after committing 43 of 49 sessions. The benchmark resumed from the verified checkpoint and the final answer was correct. Its cost includes all available receipts for both parts. One attempted GluoMem call has no receipt.

Mem0’s 166 extraction calls produced 156 valid nonempty responses and 10 valid empty responses. Each of the 148 sessions was submitted. Mem0 received source dates in each message and its metadata. Its native extraction helper defaulted its separate observation-date field to the execution date. The historical herb question was answered correctly, but that clock difference matters when interpreting temporal recall.

## Accounting and setup

Additional Cognee setup attempts used 29 provider calls, 33,260 input and 11,315 output tokens, $0.009374 in receipts, and 255.4 summed seconds. The first oracle attempt hit a tokenizer diagnostic after writing the graph. A subsequent offline-cache preflight failed before paid calls. The measured run used the complete pinned cache.

The initial matched Cognee graph writes used the benchmark adapter’s 1 GiB Ladybug limit. The 54-session case recorded a database size error while writing. The 49- and 44-session workers exited during ingestion without a native cause in their receipts. Each long case was retried with the SDK’s default 32 GiB graph limit. The matched tables include both sets of work. The other isolated workers started after the first retry passed its original failure point. A recognized native warning for an unnormalized timestamp retained as an entity was recorded and allowed through to scoring.

The campaign ledger records $2.701450 after rounding each receipt up to the nearest microdollar and holds $7.56 for 21 attempts without receipts. The tables use exact provider-returned costs. The campaign reserves a separate $2 for earlier pilots inside the $50 ceiling. Local CPU, storage and electricity are outside the API figures.

The new comparison, including LoCoMo, the unmodified adapter, all retries and the supporting-session controls, produced $1.395976 in new API receipts across 5,814 returned calls. Attempts without a new receipt numbered 1, with $0.36 reserved for them. The original GluoMem full-history scores were reused.

## Matched protocol

All systems used deepseek/deepseek-v4.1-flash-1017 via OpenRouter for generation, temperature zero, reasoning disabled, and a route denying data collection. The reader saw the same dated question and up to 8,192 UTF-8 bytes of evidence packed at whole-line boundaries. The reader and judge ceilings were 512 and 256 output tokens, respectively. Judging used the same model and pinned LongMemEval category-specific rubric. Each system used the same local 384-dimensional MiniLM weights at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41.

GluoMem used its source-event write and consolidation pipeline on SQLite at fe97d254. Mem0 OSS 2.2.1 used native extraction with inference enabled, local Qdrant (client 1.19.1), and complete date-stamped message blocks bounded at 4,096 MiniLM tokens for the existing-memory lookup. Cognee OSS 1.6.5 used native add/cognify, SQLite/LanceDB/Ladybug, and its graph completion retriever to obtain context for the common reader. Its chunk setting was 254 tokens to accommodate the shared encoder’s 256-token window with special tokens. Top ten refers to each system’s own retrieval units, including native graph triplets for Cognee.

GluoMem results come from the existing frozen run. Products ran at different times and concurrent server load varied. Query latency has one observation per history. Data and model are matched, but this selection and sample size limit accuracy and latency conclusions.
