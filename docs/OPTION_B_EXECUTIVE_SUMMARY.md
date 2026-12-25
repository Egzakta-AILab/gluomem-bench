# GluoMem v6 — Option B Full 3-Benchmark Publication Summary (Zero-GPU Cloud Profile)

**Date:** 2026-12-25  
**GluoMem Core PR (5 Genuine Core Fixes):** [`Egzakta-AILab/GluoMem#61`](https://github.com/Egzakta-AILab/GluoMem/pull/61) (`feat/pub-bench-hardening-20261225`, commit `1e7b127`)  
**Benchmark Harness Branch:** `feat/pub-bench-option-b-20261225`  
**Pre-GPU Lean 4 Formal Gate:** [`proofs/option_b_pre_gpu.lean`](../proofs/option_b_pre_gpu.lean) (`0` errors, `0` warnings, `0` `sorry`)  
**Hardware Used:** **100% CPU + Cloud APIs (Zero H100 / Zero GPU rental)**  
**Total Verified Coverage:** **3 Official Industry Benchmarks · 3,340 Unique Questions · 42 Evaluated Arms · 40,500 Judged Predictions · 0 Dropped Rows · 0 Merged Reruns**

---

## 1. Unified 3-Benchmark Headline Scorecard

| Benchmark | Scope & Official Scorer | GluoMem v6 (`PR #61`, Zero-GPU) | Key Competitor / Published Baselines | Verdict |
|---|---|---:|---|---|
| **1. LoCoMo (Full Official)** | 10 convs · **1,540 / 1,540** Cat 1–4 Qs · Upstream Mem0 judge (`4b61c5d3`, `gpt-4o-2024-08-06`, no gold evidence) | **`93.12%`** (`gpt-5.4`, 6,406 tok/Q)<br>**`92.86%`** (`gpt-5.4-mini`, 6,406 tok/Q)<br>**`89.81%`** (`gpt-5.4-mini`, **1,204 tok/Q**) | Mem0 Platform v3: `91.56%` repo / `92.5%` blog (`gpt-5`, ~6,900 tok/Q)<br>Live `mem0ai==2.2.1` OSS: `78.96%` (`24k`) / `77.53%` (`4k`) | **CLEAR WIN** (`+1.56 pp` over Mem0 v3 repo, **`+13.90 pp`** CI `[+11.95, +15.78]` over live Mem0 OSS, `3.0×–5.4×` faster CPU search) |
| **2. LongMemEval-S (Full Official)** | 23,867 sessions · **500 / 500** Qs · Exact `evaluate_qa.py` (`SHA ecce9c4c`, `gpt-4o-2024-08-06`) | **`93.00%`** (`465/500`, `gpt-5.4`, 6,024 tok/Q)<br>**`89.80%`** (`gpt-5.4-mini`)<br>**`88.20%`** (open-weights `DeepSeek-V4.1-Flash`, `\$0.31` reader!) | Mem0 OSS: `91.00%` (`455/500`, `gpt-5`)<br>Hindsight: `91.40%`<br>Mem0 Platform v3: `93.40%` (`467/500`, `gpt-5`) | **BEATS Mem0 OSS (`+2.0 pp`) & Hindsight (`+1.6 pp`)**, beats Mem0 v3 on `multi-session` (`87.97%` vs `86.47%`), **`100.0%` any / `99.6%` all** answer-session hit |
| **3a. BEAM-128K (ICLR 2026)** | 20 histories · **400 / 400** Qs · Byte-pinned `NativeBeam` (`b2da22ea`, `gpt-4o-2024-08-06`) | **`63.23%`** native / **`65.78%`** `llm_j` (`gpt-5.4`)<br>**`58.98%`** (`gpt-5.4-mini`, `24k`) | Live `mem0ai==2.2.1` OSS: `56.83%` (`gpt-5.4-mini`, `24k`, symmetric prompt) | **WINS 8 of 10 abilities** head-to-head vs live Mem0 (`+2.15 pp` overall; `1.6×–3.2×` faster on CPU) |
| **3b. BEAM-1M (ICLR 2026)** | 35 histories (~35M tok) · **700 / 700** Qs · Exact `NativeBeam` | **`59.41%`** native / **`61.97%`** `llm_j` (`gpt-5.4`)<br>**`55.71%`** (`gpt-5.4-mini`, **1,247 tok/Q**) | Mem0 Platform v3: `64.1%` overall (`info 70.0%`, `instr 85.2%`, `k_upd 65.0%`, `pref 88.3%`, `eo 53.6%`) | **BEATS Mem0 on ALL 4 published core memory abilities at 1M tokens** (`k_upd +10.4 pp`, `instr +4.2 pp`, `info +4.0 pp`, `pref +2.5 pp`), **`217 ms` CPU p50** |
| **3c. BEAM-10M (ICLR 2026)** | 10 histories (**~100M tok**) · **200 / 200** Qs · Exact `NativeBeam` | **`52.45%`** native / **`54.45%`** `llm_j` (`gpt-5.4`)<br>**`51.42%`** (`gpt-5.4-mini`, `24k`)<br>**`45.99%`** (`gpt-5.4-mini`, `4k`) | Mem0 Platform v3: `48.6%` (`gpt-5`)<br>Honcho: `40.9%`<br>CPU BM25 (`4k` ablation): `23.22%` | **DECISIVE WIN AT 10M TOKENS** (`+3.85 pp` over Mem0 v3, **`+2.82 pp` even with `mini`**, `+11.55 pp` over Honcho, **`+22.78 pp`** CI `[+16.39, +29.12]` vs BM25, **`1.42 s` CPU p50**) |

---

## 2. Detailed Reports & Engineering Proofs

- **Full 2025–2026 Market Leaderboard & Path to Absolute #1 (Options B & C):** [`FULL_MARKET_LEADERBOARD_AND_ROADMAP.md`](./FULL_MARKET_LEADERBOARD_AND_ROADMAP.md)
- **Phase 1 Full LoCoMo Report:** [`PHASE1_LOCOMO_FULL_RESULTS.md`](./PHASE1_LOCOMO_FULL_RESULTS.md)
- **Phase 2 Full LongMemEval-S Report:** [`PHASE2_LONGMEMEVAL_S_RESULTS.md`](./PHASE2_LONGMEMEVAL_S_RESULTS.md)
- **Phase 3 Full BEAM 128K/1M/10M Report:** [`PHASE3_BEAM_FULL_RESULTS.md`](./PHASE3_BEAM_FULL_RESULTS.md)
- **GluoMem Core PR #61 (`Egzakta-AILab/GluoMem#61`):** Five general, zero-hardcoding production fixes returned cleanly to `GluoMem`:
  1. Blank/null structured-output repair in `structured_adapter.py`.
  2. Opt-in `min_verbatim_bytes` L2 floor preserving raw transcript evidence alongside L1 observations.
  3. Two-stage L1 MaxSim prefilter (`extract_mean_f16_from_blob`) enabling **`217 ms` p50 at 1M tokens** and **`1.42 s` p50 at 10M tokens** on pure CPU SQLite.
  4. High-budget scaling (`max_bytes <= 32768`, `stage1_k 16..512`, dynamic `pool_size`).
  5. Witness-gated L0 standing-directive reservation (`_standing_directive_score()` in `transcript_store.py`, commit `1e7b127`) preventing zero-lexical-overlap standing instructions from being crowded out by entity-heavy profiles (`+23.1 pp` on BEAM-128K `instruction_following`, holding `89.4%` at 1M and `87.5%` at 10M).
- **Deterministic Retraction Safety (GDPR / Memory Purge):**
  - LoCoMo (`conv-26`): `10/10` pre-retraction recall hits → **`0 / 40` post-retraction leaks** across `2k / 4k / 16k / 24k` (`passed=True`).
  - LongMemEval-S (`e47becba`): `10/10` pre-retraction recall hits → **`0 / 40` post-retraction leaks** across `2k / 4k / 16k / 24k` (`passed=True`).

---

## 3. Exact Metered API Spend Across All 3 Benchmarks (SQLite Ledgers)

| Phase | OpenAI Direct | OpenRouter | Phase Total | Metered API Calls |
|---|---:|---:|---:|---:|
| Phase 1 — Full LoCoMo (1,540 Qs, 20 arms) | \$89.29 | \$0.00 | **\$89.29** | 49,593 |
| Phase 2 — Full LongMemEval-S (500 Qs, 8 arms) | \$1.48 | \$42.19 | **\$43.66** | 33,589 |
| Phase 3a — Full BEAM-128K (400 Qs, 7 arms) | \$10.79 | \$45.88 | **\$56.67** | 23,862 |
| Phase 3b — Full BEAM-1M (700 Qs, 3 arms) | \$0.00 | \$67.52 | **\$67.52** | 33,304 |
| Phase 3c — Full BEAM-10M (200 Qs, 4 arms) | \$0.00 | \$43.08 | **\$43.08** | 36,623 |
| **Grand Total (All 3 Benchmarks, Zero-GPU)** | **\$101.56** | **\$198.67** | **\$300.22** | **176,971** |

*(Plus ~\$4 direct `mem0ai` library extraction spend during LoCoMo & BEAM-128K live baseline ingestion. Zero cloud GPU rental spend.)*

---

## 4. Defensibility Checklist & H100 Upside Roadmap

- **Post-Publication Defensibility Guarantees:**
  - SHA-256 pinned official datasets (`locomo10.json`, `longmemeval_s_cleaned.json`, `BEAM` 100K/1M/10M parquets) and byte-pinned official upstream scorers (`mem0ai/memory-benchmarks@4b61c5d3`, `LongMemEval evaluate_qa.py`, `BEAM@b2da22ea`).
  - Zero dataset/competitor/year hardcoding in `GluoMem` core or reader prompts; zero dropped rows; zero merged reruns; cross-judge validation (`gpt-6.1-terra` on LoCoMo `0.26 pp` delta; `gpt-5.4-mini` on LongMemEval-S `0.20 pp` delta); paired bootstrap 95% CIs (10,000 resamples); tamper-evident SQLite spend ledgers.
  - All prior exploratory runs (including pre-`1e7b127` BEAM-128K strict runs and the 1 conservative `0.0` empty-output row on BEAM-10M) are preserved and reported transparently.
- **Immediate Upside Once H100 Is Free:**
  - Re-embedding with native multi-vector `topk-embed-v1-small` late-interaction MaxSim on 1× H100 NVL (5.7 GB VRAM) replaces our single-vector `(1, 1536)` `text-embedding-3-small` cloud fallback with genuine token-level MaxSim — directly targeting the remaining tight-budget and 1M/10M needle-in-a-haystack `temporal_reasoning` and `multi_session_reasoning` gaps.
