# Active memory lookup on 48 fresh questions

The active reader scored **46.58%** on the balanced native objective, 2.88 percentage points above fixed 2 KiB and 4.18 points below fixed 4 KiB. Compared with fixed 4 KiB, it used 7.78% fewer reader tokens and cost 12.84% less for reader calls. Its 95th-percentile answer latency was 1.042 seconds higher.

| Reader | Balanced score | Reader calls | Input tokens | Output tokens | Reader cost | Total cost with grading | Answer p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed 2 KiB | 43.71% | 48 | 29,434 | 4,013 | $0.005774 | $0.013331 | 2.716 s |
| Active lookup | 46.58% | 80 | 51,080 | 3,929 | $0.008030 | $0.016178 | 3.722 s |
| Fixed 4 KiB | 50.77% | 48 | 55,523 | 4,125 | $0.009213 | $0.016467 | 2.680 s |

| Benchmark | Fixed 2 KiB | Active lookup | Fixed 4 KiB |
|---|---:|---:|---:|
| BEAM 128K | 41.20% | 50.33% | 50.68% |
| LoCoMo | 31.25% | 56.25% | 50.00% |
| LongMemEval S, disjoint sessions | 85.71% | 71.43% | 85.71% |
| MemoryAgentBench | 16.67% | 8.33% | 16.67% |

The first call read up to 1 KiB and chose to answer directly on 16 questions and search on 32. Every first response followed the route format. A search used local BM25 with reciprocal rank fusion of the original and model-generated queries. The final call repeated the initial evidence and included up to 3 KiB of evidence in total. The largest cumulative evidence transfer was 4,087 UTF-8 bytes.

| Active stage | Calls | Input tokens | Output tokens | Cost | Provider p95 |
|---|---:|---:|---:|---:|---:|
| Initial answer or search decision | 48 | 21,325 | 1,157 | $0.003046 | 1.524 s |
| Final answer after search | 32 | 29,755 | 2,772 | $0.004984 | 3.020 s |
| Grading | 158 | 49,486 | 4,067 | $0.008148 | 1.510 s |

All 48 questions have matched grades for both controls. Active won eight, lost five and tied 35 against fixed 2 KiB. Against fixed 4 KiB it won eight, lost eight and tied 32. The active run cost $0.016178 with no outstanding reservations against its $1.25 cap.

The cohort, model, transfer limits and source hashes were frozen before dispatch. [Frozen manifest](manifest.json) · [Paired comparison and stage receipts](comparison.json) · [Ledger usage](usage.json)
