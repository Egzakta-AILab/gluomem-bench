# Handoff: gluomem-bench Iteration B Complete → Iteration C/D Multimodal & Multilingual Suite

- **Goal:** Complete Iteration B live-model progressive recall verification and Git LFS artifact hygiene, then execute Iteration C/D 4-arm native multimodal and multilingual benchmarks. (Linear: N/A)

## Done
- **Iteration B live-model benchmark:**
  - Extended `docs/research/v7_progressive_eval.py` with cross-venv CUDA `TopKMultiVectorEncoder` support (`--encoder-python`), calibrated OpenAI-compatible reader + 4-option evidence preflight, unified Step-1 progressive agent turn, answer grading, and 4 panels (`core`, `belebele`, `hotpotqa`, `locomo`).
  - Executed live run with `topk-embed-v1-small` (`e54485ebab921f2c18c4d092b3f4c40dcca26781`, CUDA RTX 4080 SUPER) + `deepseek/deepseek-v4.1-flash-1017` (OpenRouter, 513 calls, $0.0487) across 88 cases (`autoresearch/loop-261206-iter-b/results.json`, report `docs/research/V7_PROGRESSIVE_RECALL_RESULTS.md`):
    - `progressive`: 70/88 (**79.5%** accuracy, 0.5417 F1), 70/88 complete evidence, 1.59 tool calls, 1,601 B wire payload, 914.8 total tokens.
    - `wide`: 66/88 (75.0% accuracy, 0.4965 F1), 76/88 complete evidence, 1.00 call, 2,346 B wire payload, 660.7 total tokens.
    - `fixed_two`: 66/88 (75.0% accuracy, 0.5201 F1), 68/88 complete evidence, 1.00 call, 833 B wire payload, 365.3 total tokens.
    - `fixed_one`: 48/88 (54.5% accuracy, 0.4168 F1), 40/88 complete evidence, 1.00 call, 446 B wire payload, 290.8 total tokens.
- **Git artifact hygiene:**
  - Configured Git LFS in `.gitattributes` for all `*.jsonl.gz` receipts (`autoresearch/loop-261205-*/receipts.jsonl.gz`, `docs/research/*.jsonl.gz`, 4.62 MB total) and the 30k-line `autoresearch/loop-261205-broad/{v2-native-answers,results,controls,screenshots}.json` dumps.
  - Added git-tracked SHA-256 manifests (`autoresearch/loop-261205-broad/artifacts.sha256.json`, `autoresearch/loop-261205-1635/artifacts.sha256.json`, `docs/research/v7_receipts.sha256.json`).
  - Note: History rewrite (`git lfs migrate import`) was intentionally skipped to avoid force-pushing `main`; run it only if purging pre-LFS blobs from historical packfiles is desired.

## Not Done
- **Iteration C/D multimodal & multilingual benchmarks:** Done when public-API 4-arm diagnostics (`no-memory`, `OCR/ASR-only`, `retrieved native asset`, `oracle native asset`) run on LongMemEval-V2 screenshots (pixels), MOSAIC, SMMBench, mixed-language chunked Belebele/XQuAD (diagnosing Hindi Stage-1 vs Stage-2 misses), and the 60-group bilingual handoff bank.

## Next Command
```powershell
gluomem-bench\.venv\Scripts\pytest.exe gluomem-bench\tests\test_docs_links.py -q
```

## Links
- Previous handoff: `.handoffs/v7-iterations-a-b-20261205T2257Z.md`
- Report: `docs/research/V7_PROGRESSIVE_RECALL_RESULTS.md`
- Results: `autoresearch/loop-261206-iter-b/results.json`
- Proposal: `docs/research/GLUOMEM_V7_PROPOSAL.md`
