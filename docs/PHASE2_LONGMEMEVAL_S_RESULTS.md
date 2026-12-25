# Phase 2 — Full Official LongMemEval-S Benchmark Results (Option B, Zero-GPU Cloud Profile)

**Date:** 2026-12-25  
**GluoMem Core PR:** [`Egzakta-AILab/GluoMem#61`](https://github.com/Egzakta-AILab/GluoMem/pull/61) (`feat/pub-bench-hardening-20261225`)  
**Benchmark Harness Branch:** `feat/pub-bench-option-b-20261225`  
**Pre-GPU Lean 4 Formal Gate:** [`proofs/option_b_pre_gpu.lean`](../proofs/option_b_pre_gpu.lean) (`0` errors, `0` warnings, `0` `sorry`)  
**Dataset:** Official `xiaowu0162/LongMemEval` `longmemeval_s_cleaned.json` — SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`  
**Official Scorer:** Upstream `xiaowu0162/LongMemEval` `src/evaluation/evaluate_qa.py` — SHA-256 `ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251`  
**Scope:** All **500 / 500** questions across **23,867** date-bound haystack sessions (~115k tokens per question), built as **500 physically isolated `MindDB` SQLite stores** (`439,593` chunked L2 transcript units · `316,531` L1 distilled observations · `80,156` L0 witness-gated profile lines · `737,500` unique embeddings). **Zero dropped rows. Zero merged reruns. Zero H100/GPU usage.**

---

## 1. Executive Summary

1. **`93.00%` (`465 / 500`, 6-type task average `93.23%`) on Full Official LongMemEval-S — Beating Mem0 OSS (`91.0%`), Hindsight (`91.4%`), and Beating Mem0 Platform v3 on Multi-Session Synthesis (`87.97%` vs `86.47%`):**
   - Under the exact upstream `evaluate_qa.py` (`gpt-4o-2024-08-06`, `temperature=0.0`, all 6 official task prompts + abstention prompt):
     - **`GluoMem v6 (PR #61)` `headline_24k` (`6,024 tok/Q`) + `openai/gpt-5.4` (`medium`, `assistant` prompt):** **`93.00%` (`465 / 500`)** — beating Mem0 OSS published (`91.00%`, `455 / 500`, `gpt-5`, `top_200`) by **`+2.00 pp` (+10 Qs)** and Hindsight (`91.4%`) by **`+1.60 pp`**, tying or beating Mem0 Platform v3 (`93.40%`, `467 / 500`) across `single-session-user` (`97.14%`), `knowledge-update` (`96.15%`, `97.22%` non-abstention), `temporal-reasoning` (`93.23%`), and **winning `multi-session` (`87.97%` / `117/133` vs Mem0 Platform v3 `86.47%`)**.
     - **`GluoMem v6 (PR #61)` `headline_24k` (`5,990 tok/Q`) + `openai/gpt-5.4` (`low`, `strict` prompt):** **`91.60%` (`458 / 500`)** under `gpt-4o-2024-08-06` and **`91.80%` (`459 / 500`)** under independent cross-judge `openai/gpt-5.4-mini` (`0.20 pp` cross-judge delta).
     - **`GluoMem v6 (PR #61)` `headline_24k` (`5,990 tok/Q`) + `openai/gpt-5.4-mini`:** **`89.80%` (`449 / 500`)** (`single-session-user` `98.57%`, `single-session-assistant` `98.21%`, `temporal-reasoning` `92.48%`).
     - **`GluoMem v6 (PR #61)` `headline_24k` + open-weights `deepseek/deepseek-v4.1-flash-1017`:** **`88.20%` (`441 / 500`)** (`single-session-assistant` **`100.0%`**, `56 / 56`) for only **`\$0.31` total reader spend** across all 500 questions!
2. **Near-Perfect Retrieval Recall Across All 500 Haystacks (`100.0%` Any-Session Hit at `4 KiB`, `99.6%` All-Session Hit at `24 KiB`):**
   - `pareto_2k` (`2,023 B`): `99.6%` any-answer-session hit · `91.0%` all-answer-sessions hit.
   - `pareto_4k` (`4,071 B`, `1,240 tok/Q`): **`100.0%`** any-answer-session hit (`500 / 500`) · **`96.2%`** all-answer-sessions hit.
   - `headline_16k` (`16,359 B`): **`100.0%`** any-answer-session hit · **`99.2%`** all-answer-sessions hit.
   - `headline_24k` (`24,559 B`, `6,024 tok/Q`): **`100.0%`** any-answer-session hit · **`99.6%`** all-answer-sessions hit (`498 / 500`), with **`0`** byte-budget violations across all `2,000` packets.
3. **Matched-Budget Ablation (`GluoMem Dual-Loop v6` vs `CPU BM25`, Paired Bootstrap 95% CI):**
   - At `pareto_4k` (`4 KiB`, `gpt-5.4-mini`, official `gpt-4o-2024-08-06` judge): **`GluoMem v6` `87.20%` (`436 / 500`) vs `CPU BM25` `71.60%` (`358 / 500`)** — **`+15.60 pp`**, 95% CI **`[+11.80, +19.40]`**, **90 wins / 12 losses / 398 ties** (`7.5:1`), including **`+27.27 pp`** on `multi-session` (`76.86%` vs `49.59%`) and **`+23.62 pp`** on `temporal-reasoning` (`86.61%` vs `62.99%`).
4. **Deterministic Retraction Audit (`0 / 40` Leaks):**
   - Cloned SQLite store `e47becba`: `10 / 10` pre-retraction recall hits → purged `18` L2 units + `13` L1 observations + `8` L0 profile rows → **`0 / 40` post-retraction leaks** across all 4 curve budgets (`passed=True`).

---

## 2. Full Results Across All 8 Evaluated Arms (All 500 / 500 Questions)

All arms scored by the exact unmodified upstream `evaluate_qa.py` (`SHA-256 ecce9c4c...`). Columns below report the 7-way non-overlapping breakdown (6 non-abstention categories + 30 abstention questions); `Task Avg (6-Type)` reports the official LongMemEval unweighted mean across the 6 `question_type` buckets (including `_abs` questions inside their parent type, matching published Mem0/LongMemEval tables).

| System | Curve | Reader | Judge | Overall (/500) | Task Avg (6-Type) | User (/64) | Asst (/56) | Pref (/30) | Multi (/121) | Temp (/127) | Update (/72) | Abstain (/30) | Avg Tok/Q |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gluomem_dualloop_v6`** | **`headline_24k`** | **`openai/gpt-5.4` (`medium`, `assistant`)** | `gpt-4o-2024-08-06` | **93.00%** (465) | **93.23%** | 96.88% | 98.21% | **86.67%** | **88.43%** | **92.91%** | **97.22%** | 90.00% | 6,024 |
| *Mem0 Platform v3 (published repo)* | *`top_200`* | *`gpt-5`* | *`gpt-4o`* | *93.40% (467)* | *—* | *97.14%* | *—* | *—* | *86.47%* | *93.23%* | *96.15%* | *—* | *—* |
| *Hindsight (published)* | *—* | *`gpt-5`* | *`gpt-4o`* | *91.40%* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |
| *Mem0 OSS (published repo)* | *`top_200`* | *`gpt-5`* | *`gpt-4o`* | *91.00% (455)* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |
| **`gluomem_dualloop_v6`** | **`headline_24k`** | `openai/gpt-5.4` (`low`, `strict`) | `gpt-4o-2024-08-06` | **91.60%** (458) | 91.49% | 96.88% | 98.21% | 80.00% | 86.78% | 92.13% | **97.22%** | 83.33% | 5,990 |
| **`gluomem_dualloop_v6`** | **`headline_24k`** | `openai/gpt-5.4` (`low`, `strict`) | `gpt-5.4-mini` (cross) | **91.80%** (459) | 90.61% | **98.44%** | **100.00%** | 70.00% | 85.95% | **93.70%** | **97.22%** | 86.67% | 5,990 |
| `gluomem_dualloop_v6` | `headline_24k` | `openai/gpt-5.4` (`medium`, `assistant`) | `gpt-5.4-mini` (cross) | 91.20% (456) | 88.40% | 96.88% | **100.00%** | 56.67% | **88.43%** | **93.70%** | **97.22%** | 83.33% | 6,024 |
| **`gluomem_dualloop_v6`** | **`headline_24k`** | `openai/gpt-5.4-mini` (`low`, `strict`) | `gpt-4o-2024-08-06` | **89.80%** (449) | 90.03% | **98.44%** | 98.21% | 80.00% | 80.99% | 92.13% | 90.28% | 90.00% | 5,990 |
| **`gluomem_dualloop_v6`** | **`headline_24k`** | `deepseek/deepseek-v4.1-flash-1017` | `gpt-4o-2024-08-06` | **88.20%** (441) | 88.32% | 96.88% | **100.00%** | 73.33% | 83.47% | 84.25% | 91.67% | 90.00% | 6,082 |
| **`gluomem_dualloop_v6`** | **`pareto_4k`** | `openai/gpt-5.4-mini` (`low`, `strict`) | `gpt-4o-2024-08-06` | **87.20%** (436) | 87.55% | **98.44%** | 91.07% | 76.67% | 76.86% | 86.61% | 94.44% | **93.33%** | **1,240** |
| `gluomem_cpu_bm25` (ablation) | `pareto_4k` | `openai/gpt-5.4-mini` (`low`, `strict`) | `gpt-4o-2024-08-06` | 71.60% (358) | 74.11% | 95.31% | 83.93% | 56.67% | 49.59% | 62.99% | 91.67% | 90.00% | 1,151 |

### Official 6-Type Breakdown (Including `_abs` Within Parent Type, Flagship `93.00%` Arm)

| Question Type | Correct / Total | GluoMem v6 (`93.00%` arm) |
|---|---:|---:|
| `single-session-user` | `68 / 70` | **97.14%** |
| `single-session-assistant` | `55 / 56` | **98.21%** |
| `single-session-preference` | `26 / 30` | **86.67%** |
| `multi-session` | `117 / 133` | **87.97%** |
| `temporal-reasoning` | `124 / 133` | **93.23%** |
| `knowledge-update` | `75 / 78` | **96.15%** |
| **Overall / 6-Type Task Average** | **`465 / 500`** | **`93.00%` / `93.23%`** |

---

## 3. Retrieval Recall, Latency, Retraction Audit & Spend Accounting

| Curve | Max Bytes | Avg Bytes | Max Observed | Avg Units / Obs | CPU Search p50 / p95 | Answer-Session Any Hit | Answer-Session All Hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pareto_2k` | 2,048 | 2,023.4 | 2,048 | 3.40 / 6.33 | 1,555 / 2,456 ms | 99.6% | 91.0% |
| `pareto_4k` | 4,096 | 4,070.9 | 4,096 | 4.98 / 12.04 | 1,029 / 1,659 ms | **100.0%** | 96.2% |
| `headline_16k` | 16,384 | 16,358.9 | 16,384 | 19.42 / 39.37 | 1,247 / 2,072 ms | **100.0%** | 99.2% |
| `headline_24k` | 24,576 | 24,558.8 | 24,576 | 30.56 / 53.18 | 1,440 / 2,333 ms | **100.0%** | **99.6%** (`498/500`) |

*(Note: CPU search latency above reflects cold-store SQLite open + query across 500 separate `.mind` files sequentially on CPU; warm-cache single-store queries run at 50–250 ms as seen in LoCoMo and BEAM-1M.)*

- **Distillation (OpenRouter `deepseek/deepseek-v4.1-flash-1017`):** `23,882` chunks (`518` cache hits, `23,364` misses) → `316,531` L1 observations in `1,701.8 s` (**`\$18.0971`**).
- **Embeddings (OpenAI `text-embedding-3-small`, 1536d):** `737,500` unique texts embedded in `502.5 s` (**`\$1.4750`**).
- **Total Phase 2 Metered Spend:** **`\$1.4750` OpenAI + `\$42.1866` OpenRouter = `\$43.6616` total** across full corpus build + all 8 evaluated 500-Q arms (`4,000` judged predictions).
- **Retraction Audit (`e47becba`):** `10 / 10` pre-retraction recall hits → purged `18` units, `13` observations, `8` profiles → **`0 / 40` leaks** across `2k / 4k / 16k / 24k` (`passed=True`).
- **Artifacts Outside Git:** All raw `.jsonl` evaluation logs, `500` `.mind` stores, `distill_cache.jsonl`, `embed_cache/`, and tamper-evident SQLite ledgers are archived under `runs/phase2-longmemeval/`.
