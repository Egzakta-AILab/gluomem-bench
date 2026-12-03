# Embedded native and character transcript passages

The opt-in embedded SQLite SDK method combines live native recall with character-ranked transcript passages. Pass the receipt row IDs for the admitted history in source order and use the same three-part scope as ingestion.

```python
packet = client.recall_transcript_passages(
    query,
    scope=scope,
    source_event_row_ids=receipts,
    join_pages=True,
    max_bytes=4096,
)
```

Use `include_native=False` for character ranking alone. With native recall enabled, whole formatted native evidence lines may use up to half the byte budget. A native source must match the source pointer and verbatim span of a currently verified admitted witness. If the next eligible native line exceeds the remaining native allowance, the character lane uses the remaining packet budget. Character ranking uses case-folded Unicode word trigrams and four-grams with BM25, orders candidates by score divided by the square root of their UTF-8 size, and emits selected passages in source order. Exact duplicates of whole admitted native excerpts are omitted from the character lane.

Both lanes share one SQLite read snapshot. Current scope, retraction, revision, review status, quarantine and expiry govern source visibility. Joining pages requires one complete verified witness per admitted event. A missing or ambiguous witness breaks the join. An optional ranking clock cannot undo source expiry. The existing hybrid, word transcript and indexed transcript entry points keep their original behavior.

## Exact-source local replay

The replay recreated the native GluoMem store from the **54 previously admitted pages** of LoCoMo `conv-44`. It verified the frozen unified corpus hash, ordered write receipts, stored event IDs and persisted message contents before reading. The fresh SQLite file had only the admitted history. All 144 packets used at most 4,096 UTF-8 bytes, and every emitted passage or native quote matched admitted source text. No hosted call was made in this replay. [Hashes and measurements](result.json)

| Packet | Questions | Exact vs. frozen reference | Mean line Jaccard | Median / p95 lookup |
|---|---:|---:|---:|---:|
| Native baseline | 48 | 48 | 100% | 6.82 / 9.62 ms |
| Character passages | 48 | 14 | 92.56% | 27.74 / 35.58 ms |
| Native plus character passages | 48 | 17 | 92.49% | 34.58 / 46.39 ms |

All 48 mixed-mode packets were nonempty. Eleven contained both native lines and character passages. The whole-line native prefix rule often leaves only the character lane when the first native page exceeds 2 KiB. These lookup timings use a warmed local MiniLM encoder and feature a single history.

The frozen offline bridge ranked benchmark-segmented turns. The SDK ranks segments from verified persisted witnesses, using the existing transcript parser and its 1,000-byte unit limit. It checks active visibility at query time and cannot restore scrubbed text from the original dataset. The half-budget policy is shared. The SDK excludes duplicates by native verbatim excerpt, while the frozen bridge excluded exact rendered native lines. Packet overlap measures retrieval parity only.

From the umbrella workspace, with the cached pinned MiniLM model available:

```powershell
$env:PYTHONPATH = (Resolve-Path gluomem-bench).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
GluoMem/.venv/Scripts/python.exe gluomem-bench/autoresearch/scale-261203/product-bridge/run.py
GluoMem/.venv/Scripts/python.exe -m pytest -q GluoMem/tests/test_transcript_recall.py
```
