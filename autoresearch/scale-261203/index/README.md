# Persistent transcript index in embedded GluoMem

The earlier [disk replay](../../combine-261203/disk/result.json) matched 532 frozen packets from immutable eligibility projections. It tested up to 3.22 MB per projection and stored 378.90 MB across 65.44 MB of source input, including a separate excerpt copy. This iteration builds from real embedded write receipts and retains source pointers, unit sizes and digests, and six-byte term postings. Each read checks scope and active lifecycle state, then re-verifies selected excerpts against their current source events before returning text.

```python
client.replace_transcript_index("incident-log", source_event_row_ids=receipt_ids, scope=scope)
packet = client.recall_indexed_transcript("incident-log", query, scope=scope, max_bytes=4096)
```

Supply the admitted receipt IDs in chronology. Replacement is atomic and evaluates admission against the verified sources present at build time. New revisions and corrections require explicit admission by replacing the projection. Existing indexed excerpts stop serving as soon as their witnesses are corrected, superseded, quarantined, expired, or withdrawn. An empty receipt list drops the named projection. Both operations require a concrete three-part `MemoryScope`. The existing transcript read keeps its original limits and behavior.

## Initial results

Real embedded ingestion with an offline deterministic mock embedder, source-first writes, and no provider calls. The synthetic histories contain two dated units per event and include rare, frequent, absent, and multilingual terms, plus foreign-scope and pending-review receipts. Each of the six queries per size has five reopened and five second-read measurements and five comparisons against a prebuilt in-memory reference. Reopened timings include client and SQLite initialization with the OS page cache left in its normal state. Reference units come from current product provenance with the same admitted receipts. The reference corpus verification and reference packet scan have separate timings in [result.json](result.json).

| Admitted events | Source MB | Added SQLite MB | Ingest s | Build ms | Reopened rare ms | Warm rare ms | Warm common ms | Common full scan ms | Common prebuilt ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.139 | 0.266 | 0.68 | 16.9 | 4.0 | 1.4 | 2.6 | 4.6 | 0.18 |
| 4,096 | 2.217 | 2.118 | 11.18 | 292.9 | 35.7 | 31.5 | 54.2 | 76.0 | 3.09 |
| 16,384 | 8.868 | 9.179 | 46.21 | 2,396.2 | 137.5 | 134.8 | 221.6 | 300.6 | 12.21 |

Latencies in the table use medians where repeated. The 16,384-event projection added 7.83% over the size of the checkpointed native GluoMem database. The baseline already contains source events, provenance, frames, and their native indexes. Added SQLite bytes include scope and witness indexes and database page overhead.

All 270 static and 15 post-mutation comparisons matched. The largest fixture took 58.0 ms for a revision write and source withdrawal, then 141.4 ms median to read the affected projection. Full replacement to admit the revised source took 17.94 s in the first implementation. Deleting the obsolete unit rows in bulk before deleting their parent projection reduced replacement to **2.81 s** on a freshly ingested 16,384-event fixture. The same rare, common, absent, multilingual and post-mutation packet checks passed on the 4,096- and 16,384-event rerun. [Rerun measurements](refinement.json)

## Direct misses and singleton matches

Recall now loads each requested term's postings once within the same SQLite read snapshot. A query with no postings returns immediately. When every nonempty term list points to one unit, SQLite reads that unit by its composite primary key and checks current scope and lifecycle state. The existing source verifier and excerpt digest check still run before text can be returned. Multiple matching units use the existing exact BM25 ranking and packet packing. The nine transcript tests exercise the new paths alongside expiry, review, correction, withdrawal, scope, tampering, rollback and a concurrent WAL writer.

| Admitted events | Warm rare-tail before → after | Warm miss before → after | Warm common before → after | Reopened rare-tail after |
|---:|---:|---:|---:|---:|
| 4,096 | 35.59 → 0.099 ms | 34.19 → 0.029 ms | 58.18 → 54.62 ms | 2.25 ms |
| 16,384 | 141.20 → 0.093 ms | 142.92 → 0.022 ms | 238.88 → 228.10 ms | 2.50 ms |

These are medians from separate same-input runs. All 180 static and ten post-mutation byte comparisons matched. The 16,384-event rebuild took 2.80 s. Median post-mutation lookup across four queries fell from 146.45 to 0.265 ms. Three of those queries took the singleton or absent-term path. Common-term results still reflect whole-projection eligibility checks. [Query rerun](query-refinement.json) · [Prior refinement](refinement.json)

## Limits

Two full-size runs admitted 49,997 eligible events, a foreign receipt and a pending-review receipt. Adding the revision during replacement reached the 50,000-receipt limit. Each run checked 99,994 units, added 30.40 MB to a 354.25 MB native database, and passed 95 static and post-mutation assertions. Median warm lookup took about 0.10 ms for a rare identifier, 0.033 ms for a miss and 758–760 ms for the common two-term query. Replacing the projection took 18.4–19.5 s. [Capacity measurements](capacity.json) · [Repeat](capacity-refinement.json)

- Multi-candidate queries evaluate current visibility across indexed pointers to compute BM25 over the eligible corpus. A resident prebuilt corpus still had lower latency on common terms, and a write-heavy workflow should account for the measured rebuild cost.
- The indexed read uses a single SQLite read snapshot. A WAL concurrency test checks that another connection can quarantine a source frame during the read, that the in-flight read sees its starting snapshot, and that the next read sees the quarantine. The latency measurements used a single client and a normal OS page cache. Concurrent throughput and cold OS cache remain unmeasured.
- Replacement admits up to 50,000 receipts, 64 MiB of verified source, and 250,000 units. The index ranks independent source events. Use the existing bounded transcript API when joined page fragments are required.
- Term and excerpt digests and their pointer metadata are derived data. Withdrawal and expiry suppress serving immediately. The old lexical entries remain in the materialized index until replacement or drop. SQLite can retain freed pages for reuse.
- This synthetic study establishes local product behavior and storage costs. The earlier public packet replay and this larger test use distinct corpora.

From the umbrella checkout, run:

```powershell
GluoMem/.venv/Scripts/python.exe gluomem-bench/autoresearch/scale-261203/index/run.py
GluoMem/.venv/Scripts/python.exe gluomem-bench/autoresearch/scale-261203/index/run.py --sizes 4096 16384 --output gluomem-bench/autoresearch/scale-261203/index/query-refinement.json
GluoMem/.venv/Scripts/python.exe -m pytest -q GluoMem/tests/test_transcript_recall.py
```
