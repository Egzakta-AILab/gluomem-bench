# Compact verified transcript passages

The held answer comparison did not support promoting compact packing. The candidate lives in [candidate.py](candidate.py) as a local research harness. Import it from this directory alongside the embedded client. The caller supplies explicit source event receipt IDs in transcript order and their original scope.

```python
from candidate import recall_compact

packet = recall_compact(
    client,
    query,
    scope=scope,
    source_event_row_ids=receipts,
    join_pages=True,
    max_bytes=4096,
)
```

Compact mode splits verified transcript units into verbatim sentence-sized excerpts of at most 384 UTF-8 bytes. It ranks Unicode character matches with the same BM25 and byte-density scoring as the turn mode. A verified native quote can raise the score of an excerpt it contains by 20%. Set `include_native=False` to disable that nomination. Compact mode spends the budget on excerpts. It takes one candidate per original unit before returning to that unit and may keep a short preceding excerpt with each of the first three selected units. Selected excerpts are emitted in source order. The existing whole-turn packing stays the default.

The two modes share the same scoped SQLite read snapshot and source verifier. The compact mode uses only text from currently active admitted witnesses. Expired, retracted, superseded, unapproved, quarantined or tampered source records cannot supply excerpts or native nominations. Page joining uses the existing complete-witness rule. A missing or ambiguous page breaks the join.

## Local product measurements

We rebuilt the exact 54 admitted conv-44 pages, verified all stored message hashes and scopes, and reproduced 48 of 48 prior SDK control packets byte for byte. We also created a fresh source-first conv-47 store from 52 pages of pinned public input. The 150 conv-47 questions compare arms on that same local alternative writer. They use a fresh store with independent admission and avoid reopening or reconstructing removed content in the historical structured store. No hosted calls were made. All 990 packets were nonempty and satisfied both their fixed UTF-8 cap and exact admitted-source checks. [Admission and packet receipts](packet-freeze.json)

| Policy | Cap | Conv-44 median bytes / p95 lookup | Conv-47 median bytes / p95 lookup |
|---|---:|---:|---:|
| Native and whole-turn character control | 4 KiB | 4,088.5 / 46.7 ms | 4,090 / 52.3 ms |
| Compact character | 4 KiB | 4,094 / 48.4 ms | 4,093 / 50.1 ms |
| Compact with native nomination | 4 KiB | 4,094 / 61.4 ms | 4,093 / 66.6 ms |
| Native and whole-turn character control | 2 KiB | 2,033.5 / 46.8 ms | 2,040.5 / 52.6 ms |
| Compact with native nomination | 2 KiB | 2,046 / 61.0 ms | 2,046 / 65.7 ms |

The fixed ceilings give matched-cap controls at both 4 KiB and 2 KiB. A lookup still reads and verifies the admitted source before ranking. Lowering the output ceiling therefore saves bytes without a corresponding reduction in lookup time. Source context can be lost at sentence boundaries, especially when a date or speaker only appears earlier in the unit. The optional preceding excerpt only covers the highest-ranked selections. These timings and integrity checks do not measure answer quality. [Product lookup results](result.json)

From the umbrella workspace with cached MiniLM weights:

```powershell
$env:PYTHONPATH = (Resolve-Path gluomem-bench).Path
GluoMem/.venv/Scripts/python.exe gluomem-bench/autoresearch/compact-261203/product/run.py --out gluomem-bench/autoresearch/compact-261203/product/replay-local
GluoMem/.venv/Scripts/python.exe -m pytest -q gluomem-bench/autoresearch/compact-261203/product/test_candidate.py
GluoMem/.venv/Scripts/python.exe -m pytest -q GluoMem/tests/test_transcript_recall.py
```
