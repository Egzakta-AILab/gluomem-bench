# GluoMem v7 Iteration B · live progressive recall verification

6 December 2026 · GluoMem `780802d` · gluomem-bench `5110a91` (+ Iteration B live eval & LFS hygiene)

**Evidence-conditioned progressive recall achieves the highest end-to-end accuracy (`79.5%`, 70/88) across four live panels while cutting recall wire payload by 31.8% vs `wide`, at the cost of extra LLM turns when Step 2 opens.** Using the live CUDA `TopKMultiVectorEncoder` (`topk-embed-v1-small`, `e54485ebab921f2c18c4d092b3f4c40dcca26781`, `dim=256`, `index_token_vectors=True`) and a calibrated hosted flash reader (`deepseek/deepseek-v4.1-flash-1017`, 4/4 evidence preflight pass), all four arms ran through the public `EmbeddedMemoryClient` + `MemoryToolPack` API with 100% verified citation slices, zero duplicate witnesses across steps, and zero withdrawn-source leaks. [Raw summary](../../autoresearch/loop-261206-iter-b/results.json) · [Harness](v7_progressive_eval.py)

## Live 4-panel results (88 cases · 513 API calls · \$0.0487 total)

Each row compares `fixed_one` (`source_limit=1`), `fixed_two` (`source_limit=2`), `wide` (default MaxSim multi-source recall), and `progressive` (Step 1 `source_limit=1, include_candidates=True` with unified agent turn, plus optional Step 2 delta fetch via `only_event_ids` / `exclude_event_ids`). Token counts sum all LLM turns (`prompt_tokens + completion_tokens`, including reasoning tokens).

| Family (n) | `fixed_one` (Ev / Acc / Wire / Tok) | `fixed_two` (Ev / Acc / Wire / Tok) | `wide` (Ev / Acc / Wire / Tok) | `progressive` (Ev / Acc / Calls / Wire / Tok) |
|---|---:|---:|---:|---:|
| `single_source` (6) | 6/6 · 6/6 · 172 B · 174 | 6/6 · 6/6 · 339 B · 196 | 6/6 · 6/6 · 921 B · 252 | **6/6 · 6/6 · 1.00** · 646 B · 417 |
| `split_handoff` (6) | 0/6 · 0/6 · 210 B · 291 | 6/6 · 5/6 · 396 B · 367 | 6/6 · 5/6 · 567 B · 397 | **6/6 · 6/6 · 2.00** · 764 B · 821 |
| `long_chunk` (4) | 4/4 · 3/4 · 353 B · 283 | 4/4 · 4/4 · 353 B · 258 | 4/4 · 4/4 · 355 B · 317 | **4/4 · 4/4 · 1.75** · 935 B · 824 |
| `belebele` (24, EN/SR/ES/AR→EN) | 24/24 · **22/24** · 585 B · 312 | 24/24 · **22/24** · 1,147 B · 415 | 24/24 · 20/24 · 2,565 B · 667 | 24/24 · 21/24 · 1.25 · 1,385 B · 821 |
| `hotpotqa` (24, 2-hop) | 0/24 · 12/24 · 547 B · 338 | 20/24 · 20/24 · 1,017 B · 394 | 22/24 · 20/24 · 2,524 B · 695 | 18/24 · **21/24** · 1.79 · 2,396 B · 1,145 |
| `locomo` (24, 1+2 ev) | 6/24 · 5/24 · 348 B · 254 | 8/24 · 9/24 · 647 B · 347 | 14/24 · 11/24 · 3,083 B · 846 | 12/24 · **12/24** · 1.75 · 1,582 B · 942 |
| **Overall (88)** | **40/88 (45.5%) · 48/88 (54.5%) · 446 B · 291** | **68/88 (77.3%) · 66/88 (75.0%) · 833 B · 365** | **76/88 (86.4%) · 66/88 (75.0%) · 2,346 B · 661** | **70/88 (79.5%) · 70/88 (79.5%) · 1.59 · 1,601 B · 915** |

### Key findings
1. **Evidence-conditioned expansion fixes the question-only routing failure:** Unlike Iteration 3's question-only router (which dropped handoff recipients from 24/24 to 4/24), inspecting Step 1 evidence plus the top-5 `deferred_sources` manifest stopped cleanly on `single_source` (`1.00` mean calls, 6/6 accurate) and opened the later bilingual amendment on `split_handoff` (`2.00` mean calls, **6/6 complete, 6/6 accurate** vs `fixed_one` 0/6).
2. **Highest accuracy and token F1 across all arms:** `progressive` reached **79.5% accuracy (70/88)** and **0.5417 mean F1**, outperforming `wide` (75.0%, 0.4965 F1) on `split_handoff`, `belebele`, `hotpotqa`, and `locomo` while reducing mean tool wire payload by **31.8%** (`1,601 B` vs `2,346 B`).
3. **Total-token trade-off is transparent:** Opening a second turn adds a full second prompt + reasoning generation (`914.8` total tokens vs `660.7` `wide` and `365.3` `fixed_two`). `wide` remains the right default for single-shot recall, `source_limit=2` is a strong low-token Pareto point (`75.0%` accuracy at `365.3` tokens), and `include_candidates=True` + `only_event_ids`/`exclude_event_ids` wins on accuracy whenever the host agent already runs an iterative tool loop.

## Git artifact hygiene

To prevent binary receipt and per-case JSON bloat in `gluomem-bench`, the 4.62 MB of `.jsonl.gz` files and the 30k-line `autoresearch/loop-261205-broad` JSON dumps are now tracked via Git LFS in `.gitattributes`, with lightweight git-tracked SHA-256 manifests retained alongside each loop directory:
- [loop-261205-broad manifest](../../autoresearch/loop-261205-broad/artifacts.sha256.json)
- [loop-261205-1635 manifest](../../autoresearch/loop-261205-1635/artifacts.sha256.json)
- [v7 research receipts manifest](v7_receipts.sha256.json)

## Reproduction

```powershell
# GluoMem HTTP service + progressive recall suite (outside loopback sandbox)
GluoMem\.venv\Scripts\pytest.exe GluoMem\tests\service\test_transcript_recall_endpoint.py GluoMem\tests\search\test_progressive_recall.py -v

# Live 4-panel progressive recall benchmark (CUDA TopK-small + OpenRouter DeepSeek Flash)
$env:PYTHONPATH="GluoMem"
gluomem-bench\.venv\Scripts\python.exe gluomem-bench\docs\research\v7_progressive_eval.py `
  --encoder-snapshot tmp\hf-models\topk-embed-v1-small\e54485ebab921f2c18c4d092b3f4c40dcca26781 `
  --encoder-python tmp\gpu-bakeoff-venv\Scripts\python.exe `
  --device cuda `
  --reader-endpoint https://openrouter.ai/api/v1/chat/completions `
  --reader-model deepseek/deepseek-v4.1-flash-1017 `
  --panels core,belebele,hotpotqa,locomo `
  --panel-limit 24 `
  --output gluomem-bench\autoresearch\loop-261206-iter-b\results.json
```
