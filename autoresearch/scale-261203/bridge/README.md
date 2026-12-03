# Native LoCoMo and character-density bridge

Fixed character density and the GluoMem/character-density fusion both improved on the native GluoMem packets on each fixed LoCoMo history. Mem0 still had the highest score on both. Fusion gained 9 of 150 answers over fixed character density on conv-47 and tied it on conv-44.

Both bridge policies use the pinned public LoCoMo source and the exact common conv-47 reader and semantic judge. Character density reproduces the frozen 192-question public control byte-for-byte on the identical history and query. Fusion takes the longest whole-line prefix up to 2,048 UTF-8 bytes from the archived GluoMem packet, then fills the remaining 4 KiB with independently ranked character-density turns. Retrieval and packing use the query and source text. Native references enter only the common judge. No native writes or retrieval calls were repeated. Conv-47 retains the original shared-rubric native scores. Conv-44 reruns all five arms under that same rubric on the 48 original IDs, using the previously archived native packets for GluoMem, Mem0 and Cognee.

## Conv-47

| Evidence | Correct / 150 | Multi-hop / 20 | Open-ended / 13 | Single-hop / 83 | Temporal / 34 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mem0 native | 115 | 9 | 5 | 75 | 26 |
| GluoMem + character density | 103 | 8 | 8 | 66 | 21 |
| Character density | 94 | 6 | 8 | 60 | 20 |
| Cognee native | 79 | 6 | 5 | 60 | 8 |
| GluoMem native | 60 | 4 | 2 | 49 | 5 |

Fusion gained 28.67 percentage points over native GluoMem (paired 95% interval +21.33 to +36.00 points). Its delta was −8.00 points versus Mem0 (−15.33 to −0.67) and +6.00 points versus character density (0.00 to +12.00). Character density and fusion used 194,935 and 200,786 reader tokens, respectively, versus 90,341 for archived Mem0 and 62,862 for archived native GluoMem. Reader p95 was 1.97 s for character density and 1.86 s for fusion, versus 1.61 s for Mem0 and 1.91 s for GluoMem. Provider reader-plus-judge costs were $0.023854 and $0.024432 for the bridge arms. The earlier 4 KiB Mem0 and GluoMem reads and judges cost $0.012120 and $0.009948. Separate original ingestion, historical reader and judge fees remain in the results file.

## Conv-44

| Evidence | Correct / 48 | Multi-hop / 17 | Open-ended / 4 | Single-hop / 16 | Temporal / 11 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mem0 native | 29 | 10 | 0 | 13 | 6 |
| GluoMem + character density | 26 | 7 | 0 | 14 | 5 |
| Character density | 26 | 5 | 0 | 15 | 6 |
| Cognee native | 17 | 7 | 0 | 5 | 5 |
| GluoMem native | 12 | 3 | 0 | 6 | 3 |

Fusion gained 29.17 points over native GluoMem (+14.58 to +43.75) and trailed Mem0 by 6.25 points (−20.83 to +8.33). The fusion–character-density difference was 0.00 points (−8.33 to +8.33). Reader tokens were 63,078 and 63,035 for character density and fusion, 22,885 for Mem0, 39,444 for native GluoMem and 58,522 for Cognee. Reader p95 was 1.89 s and 1.54 s for the bridge arms. The two history-specific confidence intervals use paired question resampling and are conditional on the fixed history and roster.

## Source parity and scope

The conv-47 input reproduces all 31 original native source-event receipt hashes, including seven envelopes the old claim-writer later scrubbed. The character arm used 1,330 selections from those sessions out of 5,104 selected turns (153,894 displayed turn-text bytes). Fusion used 1,043 out of 4,110 selected raw turns (118,004 bytes). Every conv-47 bridge packet included at least one such turn. This is an offline simulation of source-preserving ingestion and retrieval over approved public data. It does not measure what the old store can recover after its lifecycle operations or represent a product default. Conv-44 used source-first ingestion. All 54 admitted native documents exactly matched reconstruction from its 675 public turns.

All 540 new reader requests and their 540 judges settled, with zero ungraded outcomes. The reader-body audit reconciled every exact frozen envelope. Total new settled spend was **$0.082450**. Offline packing p95 was below 0.19 ms after the history ranks were computed. This timing excludes native retrieval and is distinct from online latency.

[Machine-readable results and archived fee ledger](result.json) · [Frozen bridge and source checks](freeze.json) · [New grade receipts](grades.jsonl)
