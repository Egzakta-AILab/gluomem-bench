# Handoff: gluomem-bench v7 Evaluation Fixes & Progressive Recall → Multimodal Suite

- **Goal:** Land PR #9 evaluation bug fixes + the Iteration B progressive recall harness on `main`, then execute live-model Iteration B and native multimodal (Iteration C/D) benchmarks without heuristics or git bloat. (Linear: N/A)

## Done
- **PR #9 evaluation fixes:**
  - `docs/research/v7_broad_results.py`: Fixed the 2,048 B witness starvation bug on MAB & LongMemEval-V2 (budget now shared fairly across all `k` witnesses), included MAB's 352 `"native"` answers in `answer_n`/token accounting, and filtered punctuation-only gold references.
  - `docs/research/v7_broad_controls.py`: Vectorizes full LongMemEval-V2 state texts before clipping displayed witnesses to 1,023 bytes.
  - `docs/research/v7_broad_screenshots.py`: Guarded `reference_in_witness` sum against `None`.
  - `gluomem_bench/optimization/bench_v6_50k_latency.py`: Synced raw FTS5 bulk loader to GluoMem schema v7 `(rowid, scope_status, search_content)`.
- **Iteration B progressive recall harness:**
  - Added `docs/research/v7_progressive_eval.py` comparing `fixed_one`, `fixed_two`, `wide` (MaxSim), and evidence-conditioned `progressive` (`source_limit=1, include_candidates=True` + optional `exclude_event_ids`/`only_event_ids`) across single-source EN/SR, split bilingual handoffs + retraction, and >2.5 KiB late-chunk documents.
- **Verified:**
  - `gluomem-bench\.venv\Scripts\ruff.exe check docs/research/v7_broad_*.py docs/research/v7_progressive_eval.py gluomem_bench/optimization/bench_v6_50k_latency.py` → `All checks passed!`
  - `gluomem-bench\.venv\Scripts\pytest.exe tests/test_docs_links.py -q` → `136 passed in 0.35s`
  - `PYTHONPATH=GluoMem GluoMem\.venv\Scripts\python.exe gluomem-bench/docs/research/v7_progressive_eval.py` → `single_source` 6/6 (677 B vs `wide` 922 B), `split_handoff` 5/6 (`wide` 6/6, `fixed_one` 0/6), `long_chunk` 4/4 across all arms (0 leaks, 100% verified citations).
  - `PYTHONPATH=GluoMem GluoMem\.venv\Scripts\python.exe gluomem-bench/gluomem_bench/optimization/bench_v6_50k_latency.py` → Hybrid MaxSim p95 `28.85 ms` (`PASS < 45 ms`), CPU BM25 p95 `25.64 ms`.

## Not Done
- **Iteration B live-model run:** Done when `v7_progressive_eval.py` runs with `--encoder-snapshot <topk-small>` and a calibrated `--reader-endpoint` (7B+ or hosted flash/frontier model) plus Belebele/HotpotQA/LoCoMo panels, reporting total tokens, tool calls, complete evidence, and answer accuracy.
- **Git artifact hygiene:** Done when the 4.62 MB of binary `.jsonl.gz` receipts and 30k-line per-case JSON row dumps from `autoresearch/loop-261205-*` are moved to external artifact storage / Git LFS with SHA-256 manifests retained in git.
- **Iteration C/D multimodal & multilingual benchmarks:** Done when public-API 4-arm diagnostics (`no-memory`, `OCR/ASR-only`, `retrieved native asset`, `oracle native asset`) run on LongMemEval-V2 screenshots (pixels), MOSAIC, SMMBench, mixed-language chunked Belebele/XQuAD (diagnosing Hindi Stage-1 vs Stage-2 misses), and the 60-group bilingual handoff bank.

## Next Command
```powershell
$env:PYTHONPATH="GluoMem"; GluoMem\.venv\Scripts\python.exe gluomem-bench\docs\research\v7_progressive_eval.py --encoder-snapshot <TOPK_SNAPSHOT_DIR> --reader-endpoint <OPENAI_COMPAT_URL> --reader-model <MODEL>
```

## Links
- PR: https://github.com/Egzakta-AILab/gluomem-bench/pull/9
- Companion PR: https://github.com/Egzakta-AILab/GluoMem/pull/24
- Proposal: `docs/research/GLUOMEM_V7_PROPOSAL.md`
