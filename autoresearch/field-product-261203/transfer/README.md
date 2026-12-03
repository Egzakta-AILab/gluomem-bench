# Free-form evidence transfer

This offline replay uses the previously completed scaled-search validation and
confirmation rosters. It uses only the 401 answerable questions with native
turn annotations across BEAM-128K, LoCoMo, and LongMemEval. Support coverage
counts those labels in the served packet. There were no model calls or answer
grades.

The pure selector gets the question and source turns with their dates. It gets
no subject or field hints. The BM25 source-render control uses the same turn
pool and complete-quote renderer with source metadata included in the byte
budget. The original scaled-search control uses BM25 and native dated text.
Every arm uses the same maximum rendered UTF-8 bytes. Actual rendered sizes
and bytes beyond the source quotes are in [support.json](support.json).

| Split | Budget | Pure selector and source rendering | BM25 and source rendering | BM25 and native dated text |
| --- | ---: | ---: | ---: | ---: |
| Validation | 4,096 bytes | 34/89 | 39/89 | 45/89 |
| Validation | 1,536 bytes | 34/89 | 36/89 | 35/89 |
| Confirmation | 4,096 bytes | 128/312 | 152/312 | 154/312 |
| Confirmation | 1,536 bytes | 119/312 | 116/312 | 131/312 |

The table counts questions whose packet contains every labeled support turn.
The pure selector lost 24 such questions on confirmation at 4,096 bytes
against BM25 with the same rendering. The embedded SDK consequently keeps the
native hybrid recall ranking and abstention for active free-form requests.
Focused SQLite tests verify that the default evidence API preserves the
ordinary recall hit order before whole-passage budgeting. The table predates
that routing change and measures in-memory ranking over source turns. It
does not measure end-to-end dataset coverage with the native hybrid fallback.

Run [replay.py](replay.py) with the benchmark Python environment and a
`--data-dir` argument for each pinned scaled-search data directory. The script
writes the receipt JSON to stdout. It verifies the pinned corpus hashes and
reconstructs the completed scaled-search rosters before scoring.

## Embedded SQLite shortlist

An offline source-first probe with the mock embedder measured the median of
10 warm lookups per case. This is a local synthetic check of the bounded
hinted path.

| In-scope provenance rows | Query placement | Median | Target found |
| ---: | --- | ---: | --- |
| 2 | Unique subject | 0.285 ms | Yes |
| 131 | Matching field precedes 129 same-subject distractors | 37.724 ms | No |
| 131 | Unique subject | 0.412 ms | Yes |
| 2,131 | Unique subject outside the newest 2,048 entries | 21.843 ms | No |
| 2,132 | Unique subject in the newest entry | 21.648 ms | Yes |

The active hinted lane bounds substring matching to the newest 2,048 verified
provenance entries in the scope and tries witness verification for up to 128
matching rows in descending provenance ID order. Field ranking operates on that
shortlist. It can miss a field even when every competing passage is
off-field. Explicit history scans up to 128 eligible superseded rows in the
scope and matches their verified restored text. This probe does not measure
PostgreSQL or a production index.
