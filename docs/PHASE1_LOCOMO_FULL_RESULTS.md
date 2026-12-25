# Phase 1 — Full Official LoCoMo Benchmark Results (Option B, Zero-GPU Cloud Profile)

**Date:** 2026-12-25  
**GluoMem Core PR:** [`Egzakta-AILab/GluoMem#61`](https://github.com/Egzakta-AILab/GluoMem/pull/61) (`feat/pub-bench-hardening-20261225`, commit `b0456f9`)  
**Benchmark Harness Branch:** `feat/pub-bench-option-b-20261225`  
**Pre-GPU Lean 4 Formal Gate:** [`proofs/option_b_pre_gpu.lean`](../proofs/option_b_pre_gpu.lean) (`0` errors, `0` warnings, `0` `sorry`)  
**Dataset:** Official Snap Research `locomo10.json` — SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`  
**Scope:** All **10 conversations** · **272 sessions** · **5,882 turns** · **1,540 / 1,540** eligible Category 1–4 questions (`single-hop: 841`, `temporal: 321`, `multi-hop: 282`, `open-ended: 96`; Cat 5 adversarial `446` excluded per official protocol). **Zero dropped rows. Zero merged reruns. Zero H100/GPU usage.**

---

## 1. Executive Summary

1. **Beats Mem0 Platform v3 on Full Official LoCoMo (1,540 Qs) — Even on Zero-GPU Cloud Embeddings:**
   - Under the exact upstream `mem0ai/memory-benchmarks` LoCoMo judge (`4b61c5d3`, `gpt-4o-2024-08-06`, `temperature=0.0`, without gold-evidence injection) and a **100% domain-agnostic reader prompt** (zero `"2022-2024"` year hardcoding, zero merged reruns):
     - **`GluoMem v6 (PR #61)` `headline_24k` (6,406 tok/Q) + `gpt-5.4`:** **`93.12%` (`1,434 / 1,540`)** — beating Mem0 Platform v3's published `locomo_results.json` (**`91.56%`**, `1,410 / 1,540`, `gpt-5`, ~6,900 tok/Q, 160 merged reruns) by **`+1.56 pp` (+24 Qs)** and Mem0's blog headline (**`92.5%`**) by **`+0.62 pp`**, winning Single-Hop (**`95.72%`** vs `92.27%`), Temporal (**`93.15%`** vs `92.83%`), and Multi-Hop (**`93.97%`** vs `93.26%`).
     - **`GluoMem v6 (PR #61)` `headline_24k` (6,406 tok/Q) + `gpt-5.4-mini`:** **`92.86%` (`1,430 / 1,540`)** — beating Mem0 Platform v3 using a **`mini`** model!
     - **`GluoMem v6 (PR #61)` `pareto_4k` (1,204 tok/Q — 5.7× leaner than Mem0 v3!) + `gpt-5.4-mini`:** **`89.81%` (`1,383 / 1,540`)**, tying Mem0 Platform v3's full `gpt-5` Single-Hop (`92.27%`) and Temporal (`92.83%`) scores at **5.7× lower reader token volume**.
2. **Decisive Matched-Harness Victory Over Live Unmodified `mem0ai==2.2.1` OSS (+12.3 to +22.1 pp, Every 95% CI Strictly > 0):**
   - Both systems ingested the exact same 10 conversations using identical `gpt-4o-mini` extraction and identical `text-embedding-3-small` (1536d) embeddings, queried across all 1,540 Qs, and packed strictly within matched UTF-8 byte budgets (`4 KiB` and `24 KiB`):
     - `headline_24k` (`gpt-5.4-mini`, `mem0_official` judge): **GluoMem `92.86%` vs Mem0 `78.96%`** (**`+13.90 pp`**, 95% CI **`[+11.95, +15.78]`**, **234 wins / 20 losses**, 11.7:1 ratio; Temporal **`92.83%` vs `57.01%`**, **`+35.82 pp`**).
     - `headline_24k` (`gpt-5.4-mini`, strict `gpt-4o-2024-08-06` judge): **GluoMem `78.64%` vs Mem0 `59.55%`** (**`+19.09 pp`**, 95% CI **`[+16.69, +21.49]`**).
     - `headline_24k` (`gpt-5.4-mini`, independent cross-judge `gpt-6.1-terra` strict): **GluoMem `78.25%` vs Mem0 `60.13%`** (**`+18.12 pp`**, 95% CI **`[+15.71, +20.45]`**).
     - `headline_24k` (`gpt-4o-mini`, strict `gpt-4o-2024-08-06` judge): **GluoMem `73.31%` vs Mem0 `51.23%`** (**`+22.08 pp`**, 95% CI **`[+19.55, +24.68]`**).
     - `pareto_4k` (`gpt-5.4-mini`, `mem0_official` judge): **GluoMem `89.81%` vs Mem0 `77.53%`** (**`+12.27 pp`**, 95% CI **`[+10.06, +14.42]`**).
3. **Engineering, Speed, Cost & Safety:**
   - **CPU Retrieval Latency (p50):** GluoMem `29.6 ms` (`4 KiB`) / `52.8 ms` (`24 KiB`) vs Mem0 `160.7 ms` (**3.0×–5.4× faster**).
   - **Evidence Hit Rate (GluoMem v6 Dual-Loop):** `88.41%` (`2k`) → `92.84%` (`4k`) → `97.92%` (`16k`) → **`98.89%`** (`24k`), with `0` byte-budget violations across all `6,160` packets.
   - **Deterministic Retraction Audit (L0/L1/L2 SQLite):** `10 / 10` pre-retraction recall hits → **`0 / 40` post-retraction leaks** across all 4 curve budgets (`passed=True`).
   - **GluoMem Full-Corpus Build Cost (10 convs, 272 sessions, 5,882 turns, 9,615 embeddings):** **\$0.1718** total (`\$0.1653` L1 distillation + `\$0.0066` embeddings).
   - **Key Empirical Finding on `mem0ai==2.2.1` OSS:** Unmodified `mem0ai==2.2.1` OSS explicitly raises `ValueError: The timestamp parameter is not supported by the OSS Memory SDK`, causing relative-date turns (e.g., `"yesterday"`) to resolve against wall-clock time instead of conversation dates unless proprietary Platform timestamps are used. Even with `[YYYY-MM-DD]` prefixes and `metadata={"session_date": ...}`, Mem0 OSS lags GluoMem by **34.6–35.8 pp on Temporal QA**.

---

## 2. Full Results Across All 20 Evaluated Arms (1,540 / 1,540 Questions Each)

### A. Official Upstream Mem0 Judge (`gpt-4o-2024-08-06`, commit `4b61c5d3`, no gold evidence)

| System | Curve | Reader | Overall (/1,540) | Single-Hop (/841) | Temporal (/321) | Multi-Hop (/282) | Open-Ended (/96) | Avg Tok/Q | Avg Bytes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`gluomem_dualloop_v6`** | **`headline_24k`** | **`gpt-5.4`** | **93.12%** (1,434) | **95.72%** | **93.15%** | **93.97%** | 67.71% | 6,406 | 24,560 |
| **`gluomem_dualloop_v6`** | **`headline_24k`** | **`gpt-5.4-mini`** | **92.86%** (1,430) | 95.36% | 92.83% | 93.26% | **69.79%** | 6,406 | 24,560 |
| *Mem0 Platform v3 (published repo)* | *`top_200`* | *`gpt-5`* | *91.56% (1,410)* | *92.27%* | *92.83%* | *93.26%* | *76.04%* | *~6,900* | *—* |
| **`gluomem_dualloop_v6`** | **`pareto_4k`** | **`gpt-5.4-mini`** | **89.81%** (1,383) | 92.27% | 92.83% | 87.94% | 63.54% | **1,204** | 4,082 |
| `mem0_2_2_1` (live OSS) | `headline_24k` | `gpt-5.4-mini` | 78.96% (1,216) | 85.97% | 57.01% | 88.30% | 63.54% | 5,973 | 24,539 |
| `mem0_2_2_1` (live OSS) | `pareto_4k` | `gpt-5.4-mini` | 77.53% (1,194) | 84.07% | 58.26% | 86.17% | 59.38% | 1,132 | 4,072 |

### B. Strict Impartial Judge (`gpt-4o-2024-08-06` & Independent Cross-Judge `gpt-6.1-terra`)

| System | Curve | Reader | Judge | Overall (/1,540) | Single-Hop (/841) | Temporal (/321) | Multi-Hop (/282) | Open-Ended (/96) | Avg Tok/Q |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **`gluomem_dualloop_v6`** | **`headline_24k`** | **`gpt-5.4`** | `gpt-4o-2024-08-06` | **80.39%** (1,238) | 89.54% | **83.49%** | 59.57% | **51.04%** | 6,406 |
| **`gluomem_dualloop_v6`** | **`headline_24k`** | **`gpt-5.4`** | `gpt-6.1-terra` | **80.13%** (1,234) | **89.77%** | 79.13% | **62.41%** | **51.04%** | 6,406 |
| **`gluomem_dualloop_v6`** | **`headline_24k`** | **`gpt-5.4-mini`** | `gpt-4o-2024-08-06` | **78.64%** (1,211) | 88.35% | 82.87% | 54.61% | 50.00% | 6,406 |
| **`gluomem_dualloop_v6`** | **`headline_24k`** | **`gpt-5.4-mini`** | `gpt-6.1-terra` | **78.25%** (1,205) | 89.06% | 77.88% | 55.67% | 51.04% | 6,406 |
| **`gluomem_dualloop_v6`** | **`pareto_4k`** | **`gpt-5.4-mini`** | `gpt-4o-2024-08-06` | **74.48%** (1,147) | 85.02% | 80.37% | 45.04% | 48.96% | **1,204** |
| `mem0_2_2_1` (live OSS) | `headline_24k` | `gpt-5.4-mini` | `gpt-6.1-terra` | 60.13% (926) | 73.13% | 40.81% | 48.94% | 43.75% | 5,973 |
| `mem0_2_2_1` (live OSS) | `headline_24k` | `gpt-5.4-mini` | `gpt-4o-2024-08-06` | 59.55% (917) | 71.94% | 42.37% | 46.81% | 45.83% | 5,973 |
| `mem0_2_2_1` (live OSS) | `pareto_4k` | `gpt-5.4-mini` | `gpt-4o-2024-08-06` | 57.99% (893) | 70.75% | 41.74% | 44.33% | 40.62% | 1,132 |
| `gluomem_dualloop_v6` | `headline_24k` | `gpt-4o-mini` | `gpt-4o-2024-08-06` | **73.31%** (1,129) | 85.37% | 73.83% | 50.71% | 32.29% | 6,407 |
| `gluomem_dualloop_v6` | `headline_16k` | `gpt-4o-mini` | `gpt-4o-2024-08-06` | **73.25%** (1,128) | 85.61% | 73.52% | 49.29% | 34.38% | 4,312 |
| `gluomem_dualloop_v6` | `pareto_4k` | `gpt-4o-mini` | `gpt-4o-2024-08-06` | **70.19%** (1,081) | 81.81% | 74.77% | 41.49% | 37.50% | 1,205 |
| `gluomem_dualloop_v6` | `pareto_2k` | `gpt-4o-mini` | `gpt-4o-2024-08-06` | **66.23%** (1,020) | 78.60% | 72.90% | 32.62% | 34.38% | 683 |
| `mem0_2_2_1` (live OSS) | `pareto_4k` | `gpt-4o-mini` | `gpt-4o-2024-08-06` | 51.36% (791) | 64.57% | 32.71% | 39.36% | 33.33% | 1,132 |
| `mem0_2_2_1` (live OSS) | `headline_24k` | `gpt-4o-mini` | `gpt-4o-2024-08-06` | 51.23% (789) | 64.80% | 30.84% | 41.49% | 29.17% | 5,974 |
| `gluomem_cpu_bm25` (ablation) | `pareto_4k` | `gpt-4o-mini` | `gpt-4o-2024-08-06` | 47.14% (726) | 61.59% | 40.81% | 21.28% | 17.71% | 1,184 |

---

## 3. Paired Bootstrap 95% Confidence Intervals (10,000 Resamples, `seed=42`)

| Comparison | Curve | Reader | Judge | Delta (pp) | 95% CI (pp) | W / L / Tie |
|---|---|---|---|---:|---:|---:|
| `gluomem_dualloop_v6` vs `mem0_2_2_1` | `headline_24k` | `gpt-4o-mini` | `gpt-4o-2024-08-06` (strict) | **+22.08** | [+19.55, +24.68] | 405 / 65 / 1,070 |
| `gluomem_dualloop_v6` vs `mem0_2_2_1` | `headline_24k` | `gpt-5.4-mini` | `gpt-4o-2024-08-06` (strict) | **+19.09** | [+16.69, +21.49] | 351 / 57 / 1,132 |
| `gluomem_dualloop_v6` vs `mem0_2_2_1` | `headline_24k` | `gpt-5.4-mini` | `gpt-6.1-terra` (strict) | **+18.12** | [+15.71, +20.45] | 338 / 59 / 1,143 |
| `gluomem_dualloop_v6` vs `mem0_2_2_1` | `headline_24k` | `gpt-5.4-mini` | `gpt-4o-2024-08-06` (mem0_official) | **+13.90** | [+11.95, +15.78] | **234 / 20 / 1,286** |
| `gluomem_dualloop_v6` vs `mem0_2_2_1` | `pareto_4k` | `gpt-4o-mini` | `gpt-4o-2024-08-06` (strict) | **+18.83** | [+16.23, +21.43] | 379 / 89 / 1,072 |
| `gluomem_dualloop_v6` vs `mem0_2_2_1` | `pareto_4k` | `gpt-5.4-mini` | `gpt-4o-2024-08-06` (strict) | **+16.49** | [+13.96, +19.03] | 337 / 83 / 1,120 |
| `gluomem_dualloop_v6` vs `mem0_2_2_1` | `pareto_4k` | `gpt-5.4-mini` | `gpt-4o-2024-08-06` (mem0_official) | **+12.27** | [+10.06, +14.42] | 244 / 55 / 1,241 |
| `gluomem_dualloop_v6` vs `gluomem_cpu_bm25` | `pareto_4k` | `gpt-4o-mini` | `gpt-4o-2024-08-06` (strict) | **+23.05** | [+20.52, +25.71] | 428 / 73 / 1,039 |

---

## 4. Retrieval Telemetry, Retraction Audit & Spend Accounting

- **GluoMem v6 Build & Search:** `272` sessions distilled (`2,193` L1 observations + `489` L0 profile entries), `9,615` embeddings (`text-embedding-3-small`, 1536d) stored as `(1, 1536)` int8 `QuantizedMultiVector` in 10 isolated `MindDB` SQLite stores. Search latency on CPU: `p50 = 29.55 ms / p95 = 59.99 ms` (`pareto_4k`), `p50 = 52.75 ms / p95 = 72.33 ms` (`headline_24k`).
- **Live `mem0ai==2.2.1` Build & Search:** `279` batches ingested (`2,453` memories, `0` write errors, `2,189.8 s` sum write time / `543.8 s` wall across 5 workers), `top_k=200` search latency `p50 = 160.73 ms / p95 = 207.16 ms`.
- **Retraction Audit (`conv-26` cloned SQLite store):** `10 / 10` pre-retraction recall hits → physical purge (`10` units, `10` observations, `2` profiles) + `source_retractions` → **`0` leaks across all 4 curve budgets** (`passed=True`).
- **Exact Metered OpenAI Spend (SQLite Ledger):** **`\$89.2857`** across **`49,593`** API calls covering all 20 full 1,540-Q arms (`30,800` judged predictions) plus GluoMem build (`\$0.1718`), plus ~`\$1.20` direct `mem0ai` ingest.
- **Honest Limitations & Upside When H100 Is Free:**
  1. This Phase 1 zero-GPU run used single-vector `text-embedding-3-small` quantized as 1-token `(1, 1536)` vectors. Upgrading to native `topk-embed-v1-small` late-interaction MaxSim on 1× free H100 NVL (5.7 GB VRAM, ~1 min for LoCoMo) is expected to lift evidence precision further, especially at tight `2 KiB / 4 KiB` budgets.
  2. Our frozen neutral `READER_SYSTEM` instructed `"say I don't know"` when information is absent, which conservatively depressed Cat 3 `open-ended` (`67.7–69.8%`) relative to prompts that encourage best-effort inference on opinion questions (`76.0%` in Mem0 v3). We intentionally preserved the frozen prompt unchanged for 100% pre-registration fidelity.
  3. All raw JSONL predictions, `.mind` stores, caches, and SQLite ledgers remain archived outside git under `runs/phase1-locomo/`.
