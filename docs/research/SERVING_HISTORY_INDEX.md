# Serving unseen requests with a history-only character index

The optional index produced **byte-identical evidence packets for all 32 native validation requests** across LoCoMo, BEAM, LongMemEval-S and MemoryAgentBench. Once built, it served previously unseen requests in **0.94 ms median and 6.21 ms p95**. The median build took **151 ms**. Posting storage was **8.15 MB median** and **11.16 MB maximum** per history. Including construction, the index did not beat standalone character retrieval with warm token caches at the reuse seen in this panel.

| CPU retrieval path | Median per request | p95 per request | Mean per request |
|---|---:|---:|---:|
| Cold standalone BM25 | 18.59 ms | 44.64 ms | 18.76 ms |
| Cold standalone character BM25 and density | 37.91 ms | 101.27 ms | 42.30 ms |
| Same standalone character path with token caches retained within history | 19.77 ms | 64.01 ms | 30.59 ms |
| Character index after construction | 0.94 ms | 6.21 ms | 1.71 ms |

The validation sample contains 13 actual histories. Five histories supplied 24 distinct requests, so the other eight were single-query histories. Across those five reused histories, elapsed build plus retrieval averaged **31.79 ms per request**, versus **25.20 ms** for standalone character retrieval retaining its lexical caches or **40.47 ms** with those caches cleared before every request. Across all histories, indexed build plus retrieval averaged **61.85 ms per request**. At the mean measured saving on follow-up requests, estimated break-even was **4–10 total requests per history** across the five reused histories. This estimate charges each path its own first-request cost, excludes the first request from the steady-state saving, and extrapolates from three to seven follow-up questions per history.

## Method

The index builds from one already-authorized chronological history. For each character 3- or 4-gram, it stores compact turn IDs and the exact precomputed BM25 contribution per turn. For a new request it adds contributions in the same sorted gram order as the standalone retriever and calls the existing density packer with the same 4,096-byte budget. It stores no requests or query results. The caller must rebuild after the source history, temporal eligibility, or authorization changes.

The benchmark chose eight existing validation requests per family, favoring histories with multiple distinct queries. It ran three timing repetitions with a new index each time, ordering retrieval paths deterministically at random per history and repetition. All three character paths independently matched the precomputed batch cache, and each index's batch API matched standalone packets including turn order, text, and byte counts. The timed standalone paths kept or cleared the existing lexical token caches according to the stated comparison. Index construction and query serving were timed separately.

Posting estimates use CPython object and array sizes and exclude the source files, shared lexical caches, and packing metadata. In isolated allocation samples over one history per family, tracemalloc measured **7.23–17.03 MB** build peak including those lexical caches and construction temporaries. Timing is a local CPU measurement, not service latency. No model calls or product-default changes were made.

Run the benchmark script with one --data-dir per pinned corpus root and an --out destination. The output includes per-history timings, input provenance, query IDs, and memory measurements.

[Index](../../gluomem_bench/optimization/scaled_serving_index.py) · [Benchmark script](./serving-history-index.py) · [Measurement receipt](./serving-history-index-results.json)
