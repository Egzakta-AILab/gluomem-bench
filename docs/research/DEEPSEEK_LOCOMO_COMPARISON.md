# 150 matched LoCoMo questions

All three products ingested the same 31-session conversation, conv-47, into a fresh store. It was selected before examining product scores by sorting the ten conversation IDs by their SHA-256 hash and taking the first. The 150 eligible published questions share this one history. Categories 1–4 use the same adapted yes/no semantic judge as the earlier GluoMem evaluation. Each question searches the stored conversation independently.

| System | Correct / 150 | Scored | Input tokens | Output tokens | API USD | Write time | Median ask | p95 ask |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GluoMem | 62/150 | 150 | 827,252 | 134,065 | $0.138382 | 17.08 min | 0.71 s | 1.64 s |
| Mem0 | 118/150 | 150 | 403,027 | 17,278 | $0.030313 | 1.80 min | 0.69 s | 1.45 s |
| Cognee | 89/150 | 150 | 493,415 | 71,275 | $0.076660 | 12.36 min | 0.99 s | 2.20 s |

The GluoMem row uses the same named-human message projection as Mem0. The unmodified GluoMem adapter wrote all 689 messages with participant names in the role field. Its production policy accepted none of those roles for claim extraction. That run made zero write-model calls, delivered empty evidence on 150 questions and scored 0/150. It took 190.61 seconds and used 27,149 input tokens, 1,200 output tokens and $0.003552 for reading and judging. The adapted run maps each human to the user role and preserves the date and speaker name in the text. This is a benchmark-side change. The repository adapter still needs a fix.

Ask latency measures retrieval and reader generation for a scored question. The 95th percentile is the nearest-rank observation. The judge is excluded from ask latency and included in API totals. Local MiniLM embedding and hardware expenses are excluded from API cost.

| Question type | Questions | GluoMem correct | Mem0 correct | Cognee correct |
|---|---:|---:|---:|---:|
| multi-hop | 20 | 4 | 10 | 8 |
| open-ended | 13 | 3 | 6 | 5 |
| single-hop | 83 | 49 | 77 | 67 |
| temporal | 34 | 6 | 25 | 9 |

| System pair, A / B | Both correct | Only A correct | Only B correct | Both wrong | Unscored |
|---|---:|---:|---:|---:|---:|
| GluoMem / Mem0 | 59 | 3 | 59 | 29 | 0 |
| GluoMem / Cognee | 45 | 17 | 44 | 44 | 0 |
| Mem0 / Cognee | 84 | 34 | 5 | 27 | 0 |

## API costs by stage

| System | Stage | Calls | Receipts | Input tokens | Output tokens | API USD |
|---|---|---:|---:|---:|---:|---:|
| GluoMem | write | 594 | 594 | 755,209 | 130,607 | $0.128035 |
| GluoMem | reader | 150 | 150 | 59,735 | 3,158 | $0.008796 |
| GluoMem | judge | 150 | 150 | 12,308 | 300 | $0.001551 |
| Mem0 | write | 31 | 31 | 303,648 | 13,884 | $0.016728 |
| Mem0 | reader | 150 | 150 | 87,116 | 3,094 | $0.012066 |
| Mem0 | judge | 150 | 150 | 12,263 | 300 | $0.001519 |
| Cognee | write | 213 | 213 | 243,828 | 67,691 | $0.046670 |
| Cognee | reader | 150 | 150 | 237,104 | 3,284 | $0.028445 |
| Cognee | judge | 150 | 150 | 12,483 | 300 | $0.001545 |

GluoMem made one extraction call per session and 563 further consolidation calls. Writing accounted for $0.1280 of its $0.1384 total. Mem0 made one extraction call per session. Its reader subsequently used more input tokens per question than GluoMem’s reader, while its total API bill was lower.

## Evidence delivered to the reader

| System | Verified sessions | Empty evidence | Evidence exceeded byte budget | Median retrieval time |
|---|---:|---:|---:|---:|
| GluoMem | 31 | 0 | 0 | 0.04 s |
| Mem0 | 31 | 0 | 0 | 0.04 s |
| Cognee | 31 | 0 | 35 | 0.22 s |

The same question exposed a different retrieval miss in each system. Asked for the three names of a speaker’s dogs (question 9), GluoMem returned Ned, Mem0 returned Daisy and Max, and Cognee abstained. The reader-visible evidence contained one, two, and zero of the three names, respectively. Every retrieved byte fit the prompt in all three cases. An offline check found Ned in four of Mem0’s written memory records. The name was lost at retrieval.

On the date of a trip to Canada (question 29), Mem0 supplied a dated memory that explicitly said July 11. GluoMem supplied a plan to visit Vancouver without a departure date. Cognee supplied the relative expression ‘the day after tomorrow evening’, and its reader could not resolve it to a date. Only Mem0 received credit.

Some open-ended questions require inference. For example, the reference for question 6 is a probable place of residence. A reader that declines to infer it from indirect evidence can receive an incorrect grade under this rubric.

On exactly these question IDs, the earlier GluoMem raw-turn search scored 72/150 with the same reader and rubric. It alone got 36 correct, while the role-adapted structured store alone got 26 correct. The two paths retrieve complementary evidence. An independent holdout can test whether combining dated source turns with extracted facts improves recall.

All systems used the dated DeepSeek V4.1 Flash model over OpenRouter, the same pinned local 384-dimensional MiniLM encoder, the same reader and judge, and top-ten native retrieval followed by an 8,192-byte limit. An empty context still went to the common reader. Cognee used its graph retriever and the native 32 GiB Ladybug size setting. Conversations were preserved with speaker names and dates. The judge used the published reference answer without seeing which product generated the prediction.

The sample measures many question types about one conversation. A score difference here can depend on these speakers, events, and the benchmark rubric.
