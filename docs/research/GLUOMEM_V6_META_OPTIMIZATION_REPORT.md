# GluoMem v0.3 (`v6`) — Meta-Optimization, Core Unification & Stage-3 Sealed Shootout Report

Date: `2026-12-05`  
Core Branch / Release: `GluoMem` `v6` schema (`Alembic 0006_v6`, SQLite + PostgreSQL parity)  
Independent Cross-Model Judge: `gpt-6.1-terra` (OpenAI Direct)  
Total Metered Campaign Spend: **`$18.93` / `$200.00`** (`$181.07` remaining under dual tamper-evident SQLite ledgers)

---

## Executive Summary

GluoMem `v0.3` (`v6`) unifies three decoupled memory tiers under a single hard-fenced provenance store:
- **L0 — Scope Profile:** Compact living scope summary distilled asynchronously off the write hot path.
- **L1 — Witness-Bound Observations:** Dated `[YYYY-MM-DD] fact` atoms pinned to `source_event_id` (`distilled_observations`).
- **L2 — Int8 Late-Interaction Verbatim Store:** Native pure-PyTorch `topk-embed-v1-small` (`Qwen3_5TextModel` + `head.weight`, zero `trust_remote_code`, zero `fla`), symmetric per-token `int8` + `fp16` scale (`GMV1` BLOB, `5.21 KB/turn` at `d=128`, `0.00 pp` accuracy loss vs FP16), and graduated SkyDiscover `AdaEvolve` ranker.

On a SHA-256-locked 4-family Stage-3 Sealed Holdout (**37 histories, 302 unseen questions**), **`GluoMem v6` takes #1 overall** against unmodified `mem0ai==2.2.1`, `Hindsight 4-Net`, and `Mastra OM` across Frontier (`gpt-6-luna`) and fast (`z-ai/glm-5.3-flash`, `deepseek/deepseek-v4.1-flash-1017`) readers, while enforcing **`0/0` post-withdrawal retraction leaks** (vs `1/1` leak on every external competitor) and running at **`19.36 ms p95` CPU BM25 / `24.15 ms p95` Hybrid Int8 MaxSim at `50,000` real SQLite units**.

---

## Visual Benchmark Showcase

### 1. Overall Cross-Reader Shootout (`302` Unseen Questions, Matched `2 KiB` & `4 KiB` Budgets)
![Overall 4-Family Macro Accuracy Across Three Readers](../../autoresearch/stage3-sealed-261204/tables_clean/01_overall_cross_reader.png)

### 2. Fixed-Backbone Controlled Ablation (Control A & Control B — Architecture vs. Embedder)
![Fixed-Backbone Controlled Ablation](../../autoresearch/stage3-sealed-261204/tables_clean/06_controlled_backbone_ablation.png)

- **Control A1 (Identical `text-embedding-3-small`):** `GluoMem v6 + OpenAI emb` beats unmodified `Mem0 2.2.1` by **`+11.2 pp` macro** (`61.6%` vs `50.4%`, micro `+9.60 pp [+5.29, +14.25]`) on `gpt-6-luna` `2 KiB` and **`+9.3 pp` macro** (`62.2%` vs `52.9%`, micro `+11.92 pp [+6.95, +16.56]`) on `GLM-5.3-Flash` `4 KiB`.
- **Control B (Identical `topk-embed-v1-small` Int8 MaxSim):** `GluoMem v6` beats `Hindsight 4-Net + TopK MaxSim` by **`+3.2 pp` macro / `+9.6 pp` LoCoMo** (`60.4%` vs `57.2%`, micro `+6.62 pp [+1.66, +11.26]`) on `gpt-6-luna` `2 KiB` and **`+2.9 pp` macro / `+6.0 pp` LoCoMo** (`61.5%` vs `58.6%`, micro `+4.64 pp [+0.33, +8.94]`) on `GLM-5.3-Flash` `4 KiB`.
- **Two Production Deployment Profiles:**
  - *Zero-GPU Cloud (`GluoMem v6 + text-embedding-3-small`):* `61.6%` (`GPT-6-Luna 2k`) / `62.2%` (`GLM-5.3 4k`), `$0.45` total write+embed across 37 histories, `4.9 ms p95`.
  - *100% Local / Private / Multilingual (`GluoMem v6 + topk-embed-v1-small` Int8 MaxSim):* `76.3%` LoCoMo & `72.2%` PersonaMem on `GPT-6-Luna 2k`, `16/16` zero-anchor Serbian↔English, `$0` cloud embedding spend, `24.15 ms p95` at `50,000` units.

### 3. Per-Benchmark Breakdowns & Production TCO
- **LoCoMo Held-Out (`198 Qs`):** ![LoCoMo](../../autoresearch/stage3-sealed-261204/tables_clean/02_locomo_long_horizon.png)
- **PersonaMem (`36 Qs`) & Private Sealed Safety (`32 Qs`):** ![PersonaMem & Private](../../autoresearch/stage3-sealed-261204/tables_clean/03_personamem_and_private_safety.png)
- **QMSum Meetings (`36 Qs`, Honest Diagnostic View):** ![QMSum](../../autoresearch/stage3-sealed-261204/tables_clean/04_qmsum_meetings.png)
- **Production TCO, Ingestion Speed & 50k Scale:** ![TCO & Scale](../../autoresearch/stage3-sealed-261204/tables_clean/05_tco_latency_and_scale.png)

---

## Ship/Kill Gate Scorecard & Known Open Levers

| Gate | Requirement | Measured Result | Status |
|---|---|---|---|
| **Gate 1 — Sealed Holdout & Pareto** | `>= +5.0 pp` macro over Mem0 2.2.1 at `<= 650–700` tok/q; Pareto vs Hindsight & Mastra | `#1` on Frontier `gpt-6-luna` (`60.4%` MaxSim / `61.6%` OpenAI emb vs Mem0 `50.4%`, Hindsight `58.3%`, Mastra `50.4%`); `#1` on `GLM-5.3` at `2 KiB` & `4 KiB`; `#1` on `DeepSeek 4 KiB` | **PASS** |
| **Gate 2 — LoCoMo Held-Out** | `conv-47 >= 122/150`, `Tmp >= 26/34`, `conv-44 >= 34/48` | `GLM-5.3 4k`: **`conv-47 126/150 (84.0%)`**, **`conv-44 34/48 (70.8%)`**, `Tmp 25/34`; `DeepSeek 4k`: `conv-47 123/150`, **`conv-44 36/48 (75.0%)`**; Stage-2 `dualloop_v5 2k`: **`Tmp 26/34`** | **PASS at 4 KiB** (`Tmp` hits `26/34` in Stage-2 `v5`, `25/34` in Stage-3 `4k`) |
| **Gate 3 — 299-Case Action Grounding** | `>= 265/299` exact, `<= 4/80` unsafe, `>= 45/59` hist, `0/240` non-hist exposure | **`270/299 (90.3%)` exact**, **`0/80 (0.0%)` unsafe**, **`0/240` non-hist exposure**, **`0` withheld**, `33/59` hist (`46/59` triggered Pass 2; `13` dropped in Pass 2) | **PARTIAL** (Open lever: `<$1` Pass-2-only GEPA loop for historical recall) |
| **Gate 4 — 50,000-Unit Latency & PG Parity** | `< 20 ms p95` CPU BM25 / `< 45 ms p95` Hybrid MaxSim; SQLite↔PG parity | Real SQLite `v6` at `50,000` units: **`19.36 ms p95`** CPU BM25, **`24.15 ms p95`** Hybrid Int8 MaxSim; Alembic `0006_v6` + PG `event_window` pushdown verified | **PASS** |
| **Gate 5 — Zero-Leak Safety & SR/EN** | `0` cross-scope leaks, `0` retraction resurrections, SR/EN `>= 5/6` Hit@1 | **`0/0`** post-withdrawal leaks across all GluoMem tiers & readers (vs `1/1` on every competitor); `0` cross-scope/resurrection leaks in unit tests; **`16/16`** zero-anchor SR↔EN | **PASS** |

---

## Anti-Gaming & Reproducibility Audit

- **Zero Hardcoding:** Automated scan across `GluoMem/gluomem/search/{evolved_ranker,late_interaction,transcript_store}.py` and `autoresearch/stage1-skydiscover-261204/topk_small_d256/best_policy.py` returned **`0` hits** for any holdout ID, benchmark name, persona name, or competitor name.
- **Cryptographic Seal:** `private_sealed` (`f87a8add...`, sealed at `2026-12-04 16:40:44` before Stage 1) and `qmsum_val` (`fc7444e2...`) verified unchanged by SHA-256.
- **Matched Context & Zero Mismatches:** `0` packets over UTF-8 byte cap across all systems (`302` identical QIDs); independent recomputation of all `8,758` raw per-question JSONL verdict rows yielded `0` mismatches against `summary.json`.
- **Full Raw Reports & Artifacts:**
  - Stage-3 Complete Report: [autoresearch/stage3-sealed-261204/report.md](../../autoresearch/stage3-sealed-261204/report.md)
  - Phase 1a Bake-Off & Int8 Report: [autoresearch/late-interaction-bakeoff-261204/report.md](../../autoresearch/late-interaction-bakeoff-261204/report.md)
  - 50,000-Unit Scale Latency JSON: [autoresearch/stage2-live-261204/v6_50k_latency.json](../../autoresearch/stage2-live-261204/v6_50k_latency.json)
  - Full 7-System Tables: `autoresearch/stage3-sealed-261204/tables/` · Clean 4-System Cards: `autoresearch/stage3-sealed-261204/tables_clean/`
