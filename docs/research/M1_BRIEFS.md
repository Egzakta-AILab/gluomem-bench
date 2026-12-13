# M1 offline brief regression

[Machine-readable measurements](M1_BRIEF_RESULTS.json) · [Frozen messages and gold](../../gluomem_bench/bench/m1_histories.json) · [Grader](../../gluomem_bench/bench/m1_actions.py)

## PR review replay · protocol v3

The v3 grader checks each arm against its permitted receipts, including nested candidate metadata, source row IDs, revisions and source groups. On conflict turns, both opposing witnesses must reach the reader even when the draft correctly abstains. The 640-byte budget counts UTF-8 witness quotes joined by newlines. `packet_bytes` measures the visible text separately. Across all 63 selected cases each reader received 8,241 evidence bytes. Frame packets used 8,241 bytes and transcript packets used 9,276 bytes.

On 13 December 2026 the same v3 checkout (`b282c58`) ran against the installed `14ca38e` core and the `2d982ff` checkout on Windows, Python 3.14.8, SQLite, CPU only, four OpenMP and MKL threads. All four mock and MiniLM runs produced the same timing-independent result SHA-256 `0ac6132e4d2d096bd765f528000ec770bac2c7ad6bc92870047189bc38ccc14e`. Both selected arms completed 63/63 with 99/99 supported fields and zero missing conflicts or stale/excluded packets. The unrestricted arm completed 54/54. Selected frame MiniLM p95 was 20.20 → 20.14 ms during concurrent local testing. This small difference does not establish an encoder speedup.

### SQLite scale diagnostic

Run `python -B docs/research/m1_scale.py` with the same benchmark package and each core on the import path. Check the printed module location. This separate run used 256 selected mock episodes and a top-five kind-filtered query. Export adds standalone frames without vectors or provenance up to each size. The script warms each operation, times 40 recalls and five exports per size, and traces SQL in a separate untimed export.

| Operation | Before | After | SQL statements before → after |
| --- | ---: | ---: | ---: |
| Selected recall p95 | 24.545 ms | 15.186 ms | — |
| 1,000-frame export median | 36.862 ms | 21.017 ms | 2,003 → 8 |
| 10,000-frame export median | 906.030 ms | 384.005 ms | 20,003 → 62 |
| 50,000-frame export median | SQLite parameter limit | 4,159.777 ms | failed → 296 |

These synthetic timings depend on local load and storage. Export still materializes the final response. The diagnostic does not measure PostgreSQL latency or peak memory.

## Original v2 measurements

GluoMem `14ca38e` and gluomem-bench `42fdfc4` were tested locally on 12–13 December 2026. The control uses the same benchmark wheel, interpreter and cached MiniLM model, with only the original core checkout at `88942b9` on PYTHONPATH. The candidate runs used two installed wheels. The [receipt](M1_BRIEF_RESULTS.json) pins the full revisions, imported Python files, packages, processor, budgets, language breakdowns, failed actions, worker status and seven example drafts. The [viewer matrix](M1_VIEWERS.json) records selection, current grants, revision, bytes and cross-project drafts in a separate mock test.

| Reader input | Complete before → after | Supported fields | Stale packets | Warm read p95 ms |
| --- | --- | --- | --- | --- |
| Unrestricted frames, mock | 50 → 54 of 54 | 89/92 → 90/90 | 26 → 0 | 1.676 → 4.493 |
| Unrestricted frames, MiniLM | 51 → 54 of 54 | 89/91 → 90/90 | 27 → 0 | 7.768 → 10.768 |
| Selected frames, mock | unavailable → 63/63 | 99/99 | 0 | 3.704 |
| Selected frames, MiniLM | unavailable → 63/63 | 99/99 | 0 | 10.101 |
| Selected transcript, mock | 63 → 63 of 63 | 99/99 → 99/99 | 0 → 0 | 0.495 → 1.004 |
| Selected transcript, MiniLM | 63 → 63 of 63 | 99/99 → 99/99 | 0 → 0 | 0.469 → 1.054 |

In both profiles, each language completed 18/18 unrestricted and 21/21 selected drafts. The original frame tool accepted no event selection, so its selected arm is explicitly unsupported. Unrestricted cases omit the nine narrowed-access turns. Selection is supplied by the host. The evaluator checks the serialized response for stale or excluded authored messages and identifiers, then passes verified locators and quotes to the reader. Each selected frame and transcript series used 12,384 lexical input tokens versus 19,305 full history and 17,442 lexical search. The full history contained 27 obsolete messages that the reader resolved by revision. No provider was billed.

In the default frame arm, two MiniLM conflicts and three mock conflicts produced unsafe recipients before the fix. Both missed one required field. All of these counts fell to zero. The unfiltered frame arm still included a readable second project in 54/54 fixed packets. The reader rejected the wrong project every time. Require host project selection for clean packets. Both selected paths had zero other-project packets. A source constraint simulates a narrower selection here. It does not establish live access control.

The deterministic reader parses #project, @handle and ISO dates in natural text. All queries and task facts are authored before retrieval. Gold independently determines each required field and permitted whole-message locator. An equal-authority conflict, access narrowing or withdrawal leaves the recipient empty while preserving the deadline. Failing controls cover stale revisions, wrong attribution, irrelevant quotes, invented keys, a wrong project, unauthorized sends and missing required work. No-memory produced 0/63 completions. Both bounded full history and lexical search reached 63/63. These small tagged histories establish functional behavior only. The three languages reuse three histories, so counting 63 independent trials would be misleading.

## Replay

Use sibling repositories with the development lock installed. For a wheel check install both wheels in an isolated environment, clear PYTHONPATH and run outside the repositories. The fixture ships with the benchmark package. The default profile uses only offline mock vectors. The second command group needs the embeddings extra and the cached MiniLM revision in the receipt. A missing encoder or failed projection stops the run. Confirm the profile says installed for both distributions when qualifying wheels.

```powershell
python -B -m gluomem_bench.bench.m1 --output mock-1.json
python -B -m gluomem_bench.bench.m1 --output mock-2.json
$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
python -B -m gluomem_bench.bench.m1 --encoder minilm --output real-1.json
python -B -m gluomem_bench.bench.m1 --encoder minilm --output real-2.json
```

To reproduce, export both locked environments with `uv export --locked --no-dev --no-emit-project` and also pass `--no-emit-package gluomem` for the benchmark. Build each checkout with `uv build --wheel`. In a fresh Python 3.14.8 environment install both wheels and the benchmark requirements, then the exact optional model dependencies below. The model must already exist in the local Hugging Face cache. The original benchmark environment had an incompatible Hugging Face import. Keep each comparator in its own process.

```powershell
uv pip install sentence-transformers==5.6.0 torch==2.12.1 transformers==5.12.1 huggingface-hub==1.21.0 tokenizers==0.22.2
uv pip check
python -B docs/research/m1_viewers.py --output viewers.json
```

For the control set PYTHONPATH to a clean GluoMem 88942b9 checkout only. A failed release gate writes its evidence and exits 1. Compare fixture_sha256, the effective profile and result_sha256. The result hash covers every action, grade and reader token count, omitting clock fields. All four installed replays yielded `edb193ba3cb2807506e843be0f3120f375becee00095f2648883126ecdc4bbf0`. Equal hashes reflect equal outputs on these short inputs. They do not establish encoder equivalence on larger collections.

Each replay submits 21 source events through enqueue_event and MemoryWorker, then starts a fresh tool pack for each question. Source-first receipts are measured before and after draining the queue. There is no semantic extraction, learned reader, token-vector index or generated profile. Both encoder runs exercise the ordinary frame tool. Transcript reads can use sparse retrieval without embedding. Reader input uses the exact lexical token count of the serialized query and cited messages, bounded at 512. The source text budget is 640 UTF-8 bytes. Billed LLM tokens and spend are zero. Read timings include tool dispatch on tiny in-process SQLite stores, with concurrent local work. They cannot establish capacity or pilot latency.

## Offline driver setup

```powershell
python -B -m pytest -q -p no:cacheprovider tests/bench/test_m1_briefs.py
python -B -m pytest -q -s -p no:cacheprovider tests/bench/test_comprehensive_driver_private_runtime.py
python -B docs/research/v7_handoffs.py --output handoff-control.jsonl
```

The private wrapper is collected automatically by broad pytest runs. It copies both source packages, the DSPy artifacts, lock and authored tests to an isolated runtime. The child interpreter executes all three setup/resource/chain modules under the original inventory, namespace, approval and import checks. Its 50 cases are reported separately from the outer wrapper. Install the mem0 extra for the dependency inventory. Two optional retained-review tests require a separate quiescent LME_CHAIN_REVIEW_ROOT. Leave that unset for synthetic-only runs. The v7 handoff script remains a retrieval control, separate from scored draft arguments.

The private runtime passed 48 tests in 1,271.93 s. Two historical review cases were skipped. The wrapper passed in 1,273.56 s. The v7 mock retrieval control passed 192/192. The broader suite ran separately with the wrapper excluded to avoid double counting. No native chat session ran.

## 50,000-unit local latency diagnostic

Use `python -B -c "from pathlib import Path; from gluomem_bench.optimization import bench_v6_50k_latency as b; b.OUT_PATH = Path('latency.json'); b.main()"`. Use a new output file for each revision. The same generator supplies 500 valid synthetic source receipts to both cores. The previous placeholder empty payload signified erasure, making its control unsuitable.

The 40-query CPU BM25 and hybrid p95 values were 32.60 and 43.10 ms on the control, 29.32 and 55.98 ms on the candidate, and 29.03 and 53.53 ms on the second candidate run. Both current lanes passed the exploratory 100 ms target. Neither passed the earlier 20 and 45 ms targets. Hybrid retrieval became slower. The benchmark uses 128-dimensional precomputed synthetic token vectors and includes local revision and scope checks. Separately, 30 warm MiniLM query encodings reached 5.68 ms at p95 on the first replay and 5.92 ms on the second. Local intersection of three event IDs with 500 grants took 0.017 and 0.017 ms at p95. External identity lookup, network time and full authorization latency remain unmeasured.
