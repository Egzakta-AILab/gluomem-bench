# Option B Publication Protocol — 100% Defensible 3-Benchmark Evaluation

**Status:** Preregistered & frozen prior to live benchmark execution  
**GluoMem Core Branch (PR target `main`):** `feat/pub-bench-hardening-20261225`  
**Harness Branch:** `feat/pub-bench-option-b-20261225`  
**Pre-GPU Formal Verification:** [`proofs/option_b_pre_gpu.lean`](../proofs/option_b_pre_gpu.lean) (machine-checked with Lean 4: 0 errors, 0 warnings, 0 `sorry`)

---

## 1. Objective & Anti-Critique Defensibility Rules

This protocol is designed so every published number survives hostile public review (HN, X, academic peer review, and competing vendor audits):

1. **Zero Test-Set Contamination (Strict Dev vs. Sealed Execution):**
   - Any prompt, budget, or retrieval-weight tuning runs ONLY on small preregistered dev subsets (never on full test gold answers) and is git-tagged before launching final sealed runs.
   - Zero dataset-name, question-ID, persona-name, or competitor-name branching in `GluoMem` core (`0` hits on automated anti-hardcoding scan).
2. **Official Datasets, Official Rubrics, Official Judges — Zero Cherry-Picking:**
   - **No subsets for headline claims:** Full LoCoMo (10 conversations, **1,540 Qs**, Categories 1–4), Full LongMemEval-S (**500 Qs**), Full BEAM splits (**128K**: 20/400 Qs, **1M**: 35/700 Qs, **10M**: 10/200 Qs).
   - **Exact official upstream judges & rubrics:**
     - LoCoMo: Official binary QA accuracy (`gpt-4o` judge) + cross-judge audit (`gpt-6.1-terra`).
     - LongMemEval-S: Official `evaluate_qa.py` per-category prompts (`gpt-4o` judge, incl. temporal ±1-day tolerance, knowledge-update acceptance, strict abstention grading) + cross-judge audit.
     - BEAM: Official nugget rubric (`0.0 / 0.5 / 1.0`, `gpt-4o` judge) + native event-ordering Kendall-tau metric.
   - **Zero dropped rows:** Every failed or timed-out call fails closed and is counted in the denominator (or explicitly retried under bounded policy and recorded in receipts).
3. **Dual-Curve Full Disclosure (Eliminating the "Budget Trick" Critique):**
   - **Curve A — Efficiency / Pareto (`2 KiB` & `4 KiB`, ~600–1,200 tok/Q):** Direct same-harness head-to-head against unmodified `mem0ai` OSS, `Hindsight 4-Net`, and `Zep/Graphiti` at identical byte budgets, reader model, and judge. Includes p50/p95 retrieval latency, write TCO, and **0/0 retraction-leak verification**.
   - **Curve B — Headline Leaderboard (`16 KiB` & `24 KiB`, ~4,000–6,000 tok/Q):** Directly comparable to (and still leaner than!) Mem0 Platform v3's published ~6,900 tok/Q retrieval footprint, with guaranteed L2 verbatim floor (`min_verbatim_bytes`) and:
     - Frontier API reader (`gpt-4o` and `gpt-5` / `gpt-6-luna`), AND
     - Sovereign open-weights reader (`deepseek-v4.1-flash` on local H100) over the **exact same frozen GluoMem stores**.
4. **Stateless Session-Level L1 Caching Soundness & Temporal Date Safety (LongMemEval-S):**
   - Verified directly on SHA-pinned `longmemeval_s_cleaned.json`: 500 haystacks contain **23,867** session occurrences built from 19,195 unique `session_id`s (18,464 unique raw contents, 22.6% reuse), **but all 23,867 `(session_date, content)` pairs are distinct** because distractor sessions carry different `haystack_dates` across questions!
   - Because GluoMem's sleep-time distiller (`distill_session`) resolves relative dates ("yesterday", "last Friday") against `session_date`, our `SessionDistillCache` keys strictly on `sha256(prompt_sha || model || session_date || canonical_turns)`. This guarantees **zero temporal-anchor corruption**, **zero cross-question leakage** (formally proved in `proofs/option_b_pre_gpu.lean`), and instant crash-resume across retries.
   - Each of the 500 LongMemEval-S questions receives its own isolated scope/store containing ONLY its own haystack sessions.
5. **Cryptographic Reproducibility & Public Receipts:**
   - Every dataset file is SHA-256 pinned before execution.
   - Every run emits raw per-question JSONL predictions, exact evidence byte/token counts, judge verdicts, paired bootstrap 95% confidence intervals (10,000 resamples), and tamper-evident spend ledgers (`rescore --check` reproducible offline with zero LLM calls).
   - Source datasets, deployment profiles, API keys, and raw artifacts stay strictly outside git repositories.

---

## 2. Benchmark Suite & Pinned Datasets

| Phase | Benchmark | Official Scope | Raw Tokens (approx.) | Official Target to Beat | Budget Curves |
|---|---|---|---|---|---|
| **Phase 1** | **LoCoMo** (`locomo10.json`) | 10 convs · 272 sessions · **1,540 Qs** (Cat 1–4) | ~0.3M | Mem0 v3: **92.5%** · EverMemOS: 94.0–94.6% · Hindsight: ~92% | 2 KiB, 4 KiB, 16 KiB, 24 KiB |
| **Phase 2** | **LongMemEval-S** (`longmemeval_s_cleaned.json`) | 500 haystacks · **500 Qs** | ~62.8M (23,867 date-bound sessions; 18,464 unique contents) | Mem0 v3: **94.4%** · EverMemOS: 94.0% · Supermemory: 94.0% · Hindsight: 91.4–94.6% | 2 KiB, 4 KiB, 16 KiB, 24 KiB |
| **Phase 3a** | **BEAM-128K** (`100K` split) | 20 histories · **400 Qs** | ~3.3M | Head-to-head live Mem0 / Hindsight / Zep | 4 KiB, 16 KiB, 24 KiB |
| **Phase 3b** | **BEAM-1M** (`1M` split) | 35 histories · **700 Qs** | ~43.0M | Mem0 v3: **64.1%** | 4 KiB, 16 KiB, 24 KiB |
| **Phase 3c** | **BEAM-10M** (`10M` split) | 10 histories · **200 Qs** | ~125.0M | Mem0 v3: **48.6%** | 4 KiB, 16 KiB, 24 KiB |

---

## 3. Core Fixes Required & Landed on `GluoMem` PR Branch (`feat/pub-bench-hardening-20261225`)

All four gaps discovered in `GluoMem` `main` (`78114e4`) are fixed directly in core with offline regression tests (zero benchmark hacks):

1. **Empty / whitespace-only structured generation hardening (`gluomem/llm/structured_adapter.py`):** Explicitly catches `None` and blank/whitespace completions (as well as DSPy's empty-response error) and emits targeted non-echoing `empty_output` repair instructions on the bounded `validation_retries=1` retry.
2. **Guaranteed L2 verbatim floor (`min_verbatim_bytes` across `transcript_store.py`, `schemas.py`, `app.py`, `sdk.py`):** Caps L1 observation budget so L2 verbatim passages are mathematically guaranteed their reserved floor even on high `obs_fraction` or long-transcript narratives (QMSum / BEAM-1M / BEAM-10M), while preserving `bytes_used <= max_bytes`.
3. **Two-stage L1 observation MaxSim prefilter (`transcript_store.py`, `late_interaction.py`):** Eliminates O(N) brute-force `multivec_blob` decoding over 50k–100k BEAM-10M observations by slicing only the `mean_f16` header vector (`extract_mean_f16_from_blob`) for Stage-1 mean+BM25 shortlisting (`<= stage1_k`), preserving exact byte-identical behavior for small scopes (`<= stage1_k`).
4. **High-budget recall scaling (`evolved_ranker.py`, `transcript_store.py`, `schemas.py`):** Raises `/v1/transcript:recall` `max_bytes` ceiling to `32768`, exposes `stage1_k` (`16..512`), scales candidate `pool_size = max(150, budget // 64)`, L0 profile cap (`5..16` within 12%), and ±1 neighbor expansion (`max(64, stage1_k // 2)`) — 100% identical at `<= 4 KiB`, unstarved at `16–24 KiB`.

---

## 4. Execution Gates & Hardware Allocation

- **Without H100 (ready now):**
  - Core PR fixes & offline unit tests (`pytest`, `ruff`, `pyrefly`).
  - Lean 4 pre-GPU formal verification gate (`lean proofs/option_b_pre_gpu.lean`).
  - Dataset download & SHA-256 verification (`--preflight`).
  - Optional: Phase 1 (LoCoMo 1,540 Qs) can even run via OpenRouter/OpenAI API + CPU/local GPU (~$10–$20) whenever authorized.
- **When H100 is free (user GO required):**
  - **1× free H100 NVL (GPU 1 or 5):** L2 `topk-embed-v1-small` (5.7 GB VRAM) encodes all ~185M unique tokens across all 3 benchmarks in **~35–45 minutes** ($0).
  - **L1 Sleep-Time Distillation:** Either OpenRouter `deepseek/deepseek-v4.1-flash-1017` (~$20–$25, ~6–10 hours parallel) OR local 4×H100 NVL `v41flash` ($0, ~3 days overnight).
  - **Frontier Reader + Official `gpt-4o` Judge:** OpenAI Batch API (50% discount) + sovereign `deepseek-v4.1-flash` column on local H100 ($0).
  - **Stop-gates:** Do NOT proceed from Phase 1 → Phase 2 → Phase 3 until the preceding phase passes completeness (`0` partial stores), anti-hardcoding audit, and target accuracy thresholds.
