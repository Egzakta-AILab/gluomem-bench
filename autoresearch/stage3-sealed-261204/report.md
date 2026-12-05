# GluoMem v0.3 (v6) — Stage-3 Sealed Holdout & Dual-Track Competitor Shootout Report

Date: `2026-12-04`
Independent Cross-Model Judge: `gpt-6.1-terra` (OpenAI Direct)
Sealed Holdout Cohort: **302 unseen questions** across 4 distinct benchmark families:
- `private_sealed` (32 Qs, 10 histories, SHA-256 `f87a8add...`, sealed before Stage 1)
- `qmsum_val` (36 Qs, 12 unseen meetings, SHA-256 `fc7444e2...`)
- `personamem_held` (36 Qs, 13 held personas, SHA-256 `adf63c4f...`)
- `locomo_held` (198 Qs, `conv-44` 48 + `conv-47` 150, SHA-256 `79fa87e9...`)

## Reader 1: `deepseek/deepseek-v4.1-flash-1017` (OpenRouter)

### Evidence Budget: `2048 B`

| System | Track | 4-Fam Macro | Worst Fam | Private (32) | QMSum (36) | PersonaMem (36) | LoCoMo (198) | c44 / c47 / Tmp | Avg Tok/q | Write USD | Write s | Read USD | Retract Leaks (Ev/Pred) | Search p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gluomem_cpu_bm25` | A | **37.8%** | 2.8% | 25/32 (78.1%) | 1/36 (2.8%) | 5/36 (13.9%) | 112/198 (56.6%) | 24/48 · 88/150 · 19/34 | 617 | $0.0000 | 0.0s | $0.0435 | **0/0** (all 4/0) | 1.8 ms |
| `gluomem_gemma2_dec3` | A | **47.7%** | 13.9% | 29/32 (90.6%) | 5/36 (13.9%) | 8/36 (22.2%) | 127/198 (64.1%) | 22/48 · 105/150 · 16/34 | 637 | $0.0000 | 0.0s | $0.0502 | **0/0** (all 4/0) | 0.8 ms |
| `gluomem_topk_l2_evolved` | A | **46.5%** | 8.3% | 29/32 (90.6%) | 3/36 (8.3%) | 7/36 (19.4%) | 134/198 (67.7%) | 28/48 · 106/150 · 20/34 | 618 | $0.0000 | 0.0s | $0.0500 | **0/0** (all 4/0) | 1.9 ms |
| `gluomem_dualloop_v6` | A | **51.3%** | 2.8% | 29/32 (90.6%) | 1/36 (2.8%) | 13/36 (36.1%) | 150/198 (75.8%) | 31/48 · 119/150 · 23/34 | 649 | $0.4328 | async** | $0.0475 | **0/0** (all 4/0) | 2.6 ms |
| `mem0_2_2_1` | B | **46.5%** | 13.9% | 28/32 (87.5%) | 5/36 (13.9%) | 7/36 (19.4%) | 129/198 (65.1%) | 23/48 · 106/150 · 25/34 | 533 | unmetered* | 10722.2s | $0.0461 | **1/1** (all 5/1) | 513.8 ms |
| `mastra_om` | B | **45.3%** | 16.7% | 29/32 (90.6%) | 6/36 (16.7%) | 11/36 (30.6%) | 86/198 (43.4%) | 21/48 · 65/150 · 12/34 | 582 | $0.2196 | 645.1s | $0.0502 | **1/1** (all 5/1) | 0.3 ms |
| `hindsight_4net` | B | **52.7%** | 11.1% | 28/32 (87.5%) | 4/36 (11.1%) | 16/36 (44.4%) | 134/198 (67.7%) | 28/48 · 106/150 · 23/34 | 628 | $0.3208 | 470.7s | $0.0511 | **1/1** (all 5/1) | 1.8 ms |

_* `mem0_2_2_1` executes LLM fact-extraction/update batches (810 batches) and OpenAI `text-embedding-3-small` calls inside the unmodified `mem0ai==2.2.1` SDK outside `meta_ledger`; its write cost is reported transparently as unmetered alongside measured wall-clock write time (`10,722.25 s`) and search latency (`367.6 ms p50 / 513.8 ms p95`)._
_** `gluomem_dualloop_v6` runs L0/L1 sleep-time distillation asynchronously off the write hot-path (`$0.4328` total across all 37 histories; L2 ingestion is instant local Int8 MaxSim with `0` LLM calls)._

**Paired Bootstrap 95% CIs (`gluomem_dualloop_v6` vs competitors at `2048 B`):**
- `dualloop_vs_mem0_2_2_1`: **+7.95 pp [+2.98, +12.91]**
- `dualloop_vs_mastra_om`: **+20.20 pp [+14.24, +26.49]**
- `dualloop_vs_hindsight_4net`: **+3.64 pp [-0.66, +7.95]**
- `dualloop_vs_gluomem_gemma2_dec3`: **+7.95 pp [+3.64, +12.25]**
- `dualloop_vs_gluomem_cpu_bm25`: **+16.56 pp [+12.25, +21.52]**

### Evidence Budget: `4096 B`

| System | Track | 4-Fam Macro | Worst Fam | Private (32) | QMSum (36) | PersonaMem (36) | LoCoMo (198) | c44 / c47 / Tmp | Avg Tok/q | Write USD | Write s | Read USD | Retract Leaks (Ev/Pred) | Search p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gluomem_cpu_bm25` | A | **45.0%** | 11.1% | 25/32 (78.1%) | 4/36 (11.1%) | 9/36 (25.0%) | 130/198 (65.7%) | 27/48 · 103/150 · 24/34 | 1093 | $0.0000 | 0.0s | $0.0660 | **0/0** (all 4/0) | 1.8 ms |
| `gluomem_gemma2_dec3` | A | **51.1%** | 11.1% | 29/32 (90.6%) | 4/36 (11.1%) | 13/36 (36.1%) | 132/198 (66.7%) | 26/48 · 106/150 · 18/34 | 1117 | $0.0000 | 0.0s | $0.0689 | **0/0** (all 4/0) | 0.8 ms |
| `gluomem_topk_l2_evolved` | A | **51.0%** | 11.1% | 29/32 (90.6%) | 4/36 (11.1%) | 11/36 (30.6%) | 142/198 (71.7%) | 29/48 · 113/150 · 21/34 | 1102 | $0.0000 | 0.0s | $0.0725 | **0/0** (all 4/0) | 1.9 ms |
| `gluomem_dualloop_v6` | A | **58.7%** | 16.7% | 29/32 (90.6%) | 6/36 (16.7%) | 17/36 (47.2%) | 159/198 (80.3%) | 36/48 · 123/150 · 24/34 | 1122 | $0.4328 | async** | $0.0714 | **0/0** (all 4/0) | 2.6 ms |
| `mem0_2_2_1` | B | **53.4%** | 25.0% | 28/32 (87.5%) | 9/36 (25.0%) | 13/36 (36.1%) | 129/198 (65.1%) | 24/48 · 105/150 · 23/34 | 824 | unmetered* | 10722.2s | $0.0618 | **1/1** (all 5/1) | 513.8 ms |
| `mastra_om` | B | **47.8%** | 22.2% | 30/32 (93.8%) | 8/36 (22.2%) | 12/36 (33.3%) | 83/198 (41.9%) | 19/48 · 64/150 · 12/34 | 1027 | $0.2196 | 645.1s | $0.0694 | **1/1** (all 5/1) | 0.3 ms |
| `hindsight_4net` | B | **54.8%** | 11.1% | 28/32 (87.5%) | 4/36 (11.1%) | 18/36 (50.0%) | 140/198 (70.7%) | 31/48 · 109/150 · 26/34 | 1087 | $0.3208 | 470.7s | $0.0713 | **1/1** (all 5/1) | 1.8 ms |

_* `mem0_2_2_1` executes LLM fact-extraction/update batches (810 batches) and OpenAI `text-embedding-3-small` calls inside the unmodified `mem0ai==2.2.1` SDK outside `meta_ledger`; its write cost is reported transparently as unmetered alongside measured wall-clock write time (`10,722.25 s`) and search latency (`367.6 ms p50 / 513.8 ms p95`)._
_** `gluomem_dualloop_v6` runs L0/L1 sleep-time distillation asynchronously off the write hot-path (`$0.4328` total across all 37 histories; L2 ingestion is instant local Int8 MaxSim with `0` LLM calls)._

**Paired Bootstrap 95% CIs (`gluomem_dualloop_v6` vs competitors at `4096 B`):**
- `dualloop_vs_mem0_2_2_1`: **+10.60 pp [+5.96, +15.24]**
- `dualloop_vs_mastra_om`: **+25.83 pp [+19.87, +31.79]**
- `dualloop_vs_hindsight_4net`: **+6.95 pp [+2.32, +11.26]**
- `dualloop_vs_gluomem_gemma2_dec3`: **+10.93 pp [+6.29, +15.23]**
- `dualloop_vs_gluomem_cpu_bm25`: **+14.24 pp [+8.94, +19.54]**

## Reader 2: `z-ai/glm-5.3-flash` (OpenRouter)

### Evidence Budget: `2048 B`

| System | Track | 4-Fam Macro | Worst Fam | Private (32) | QMSum (36) | PersonaMem (36) | LoCoMo (198) | c44 / c47 / Tmp | Avg Tok/q | Write USD | Write s | Read USD | Retract Leaks (Ev/Pred) | Search p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gluomem_topk_l2_evolved` | A | **46.7%** | 11.1% | 28/32 (87.5%) | 4/36 (11.1%) | 7/36 (19.4%) | 136/198 (68.7%) | 28/48 · 108/150 · 22/34 | 598 | $0.0000 | 0.0s | $0.0698 | **0/0** (all 4/3) | 1.9 ms |
| `gluomem_dualloop_v6` | A | **56.4%** | 22.2% | 28/32 (87.5%) | 8/36 (22.2%) | 15/36 (41.7%) | 147/198 (74.2%) | 31/48 · 116/150 · 22/34 | 629 | $0.4328 | async** | $0.0692 | **0/0** (all 4/4) | 2.6 ms |
| `mem0_2_2_1` | B | **47.8%** | 13.9% | 26/32 (81.2%) | 5/36 (13.9%) | 11/36 (30.6%) | 130/198 (65.7%) | 24/48 · 106/150 · 25/34 | 517 | unmetered* | 10722.2s | $0.0680 | **1/1** (all 5/5) | 513.8 ms |
| `mastra_om` | B | **47.9%** | 22.2% | 27/32 (84.4%) | 8/36 (22.2%) | 14/36 (38.9%) | 91/198 (46.0%) | 23/48 · 68/150 · 12/34 | 564 | $0.2196 | 645.1s | $0.0704 | **1/1** (all 5/5) | 0.3 ms |
| `hindsight_4net` | B | **51.5%** | 11.1% | 27/32 (84.4%) | 4/36 (11.1%) | 16/36 (44.4%) | 131/198 (66.2%) | 25/48 · 106/150 · 24/34 | 604 | $0.3208 | 470.7s | $0.0728 | **1/1** (all 5/4) | 1.8 ms |

_* `mem0_2_2_1` executes LLM fact-extraction/update batches (810 batches) and OpenAI `text-embedding-3-small` calls inside the unmodified `mem0ai==2.2.1` SDK outside `meta_ledger`; its write cost is reported transparently as unmetered alongside measured wall-clock write time (`10,722.25 s`) and search latency (`367.6 ms p50 / 513.8 ms p95`)._
_** `gluomem_dualloop_v6` runs L0/L1 sleep-time distillation asynchronously off the write hot-path (`$0.4328` total across all 37 histories; L2 ingestion is instant local Int8 MaxSim with `0` LLM calls)._

**Paired Bootstrap 95% CIs (`gluomem_dualloop_v6` vs competitors at `2048 B`):**
- `dualloop_vs_mem0_2_2_1`: **+8.61 pp [+3.63, +13.91]**
- `dualloop_vs_mastra_om`: **+19.21 pp [+13.25, +25.50]**
- `dualloop_vs_hindsight_4net`: **+6.62 pp [+1.99, +11.26]**

### Evidence Budget: `4096 B`

| System | Track | 4-Fam Macro | Worst Fam | Private (32) | QMSum (36) | PersonaMem (36) | LoCoMo (198) | c44 / c47 / Tmp | Avg Tok/q | Write USD | Write s | Read USD | Retract Leaks (Ev/Pred) | Search p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gluomem_topk_l2_evolved` | A | **50.9%** | 11.1% | 27/32 (84.4%) | 4/36 (11.1%) | 13/36 (36.1%) | 143/198 (72.2%) | 30/48 · 113/150 · 21/34 | 1076 | $0.0000 | 0.0s | $0.0966 | **0/0** (all 4/4) | 1.9 ms |
| `gluomem_dualloop_v6` | A | **61.5%** | 22.2% | 28/32 (87.5%) | 8/36 (22.2%) | 20/36 (55.6%) | 160/198 (80.8%) | 34/48 · 126/150 · 25/34 | 1100 | $0.4328 | async** | $0.0978 | **0/0** (all 4/4) | 2.6 ms |
| `mem0_2_2_1` | B | **52.9%** | 25.0% | 26/32 (81.2%) | 9/36 (25.0%) | 14/36 (38.9%) | 132/198 (66.7%) | 25/48 · 107/150 · 24/34 | 808 | unmetered* | 10722.2s | $0.0807 | **1/1** (all 5/5) | 513.8 ms |
| `mastra_om` | B | **51.1%** | 30.6% | 27/32 (84.4%) | 11/36 (30.6%) | 16/36 (44.4%) | 89/198 (45.0%) | 22/48 · 67/150 · 12/34 | 1007 | $0.2196 | 645.1s | $0.1003 | **1/1** (all 5/5) | 0.3 ms |
| `hindsight_4net` | B | **56.0%** | 13.9% | 27/32 (84.4%) | 5/36 (13.9%) | 20/36 (55.6%) | 139/198 (70.2%) | 29/48 · 110/150 · 24/34 | 1056 | $0.3208 | 470.7s | $0.0999 | **1/1** (all 5/4) | 1.8 ms |

_* `mem0_2_2_1` executes LLM fact-extraction/update batches (810 batches) and OpenAI `text-embedding-3-small` calls inside the unmodified `mem0ai==2.2.1` SDK outside `meta_ledger`; its write cost is reported transparently as unmetered alongside measured wall-clock write time (`10,722.25 s`) and search latency (`367.6 ms p50 / 513.8 ms p95`)._
_** `gluomem_dualloop_v6` runs L0/L1 sleep-time distillation asynchronously off the write hot-path (`$0.4328` total across all 37 histories; L2 ingestion is instant local Int8 MaxSim with `0` LLM calls)._

**Paired Bootstrap 95% CIs (`gluomem_dualloop_v6` vs competitors at `4096 B`):**
- `dualloop_vs_mem0_2_2_1`: **+11.59 pp [+7.28, +16.23]**
- `dualloop_vs_mastra_om`: **+24.17 pp [+18.21, +30.46]**
- `dualloop_vs_hindsight_4net`: **+8.28 pp [+3.97, +12.91]**

## Reader 3: `gpt-6-luna` (OpenAI Direct Frontier)

### Evidence Budget: `2048 B`

| System | Track | 4-Fam Macro | Worst Fam | Private (32) | QMSum (36) | PersonaMem (36) | LoCoMo (198) | c44 / c47 / Tmp | Avg Tok/q | Write USD | Write s | Read USD | Retract Leaks (Ev/Pred) | Search p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gluomem_topk_l2_evolved` | A | **54.4%** | 11.1% | 28/32 (87.5%) | 4/36 (11.1%) | 19/36 (52.8%) | 131/198 (66.2%) | 27/48 · 104/150 · 20/34 | 585 | $0.0000 | 0.0s | $0.7119 | **0/0** (all 4/0) | 1.9 ms |
| `gluomem_dualloop_v6` | A | **60.4%** | 5.6% | 28/32 (87.5%) | 2/36 (5.6%) | 26/36 (72.2%) | 151/198 (76.3%) | 33/48 · 118/150 · 22/34 | 619 | $0.4328 | async** | $0.7245 | **0/0** (all 4/0) | 2.6 ms |
| `mem0_2_2_1` | B | **50.4%** | 13.9% | 28/32 (87.5%) | 5/36 (13.9%) | 13/36 (36.1%) | 127/198 (64.1%) | 22/48 · 105/150 · 22/34 | 511 | unmetered* | 10722.2s | $0.6307 | **1/1** (all 5/1) | 513.8 ms |
| `mastra_om` | B | **50.4%** | 11.1% | 27/32 (84.4%) | 4/36 (11.1%) | 23/36 (63.9%) | 84/198 (42.4%) | 20/48 · 64/150 · 10/34 | 558 | $0.2196 | 645.1s | $0.6782 | **1/1** (all 5/1) | 0.3 ms |
| `hindsight_4net` | B | **58.3%** | 11.1% | 28/32 (87.5%) | 4/36 (11.1%) | 25/36 (69.4%) | 129/198 (65.1%) | 27/48 · 102/150 · 22/34 | 597 | $0.3208 | 470.7s | $0.6944 | **1/1** (all 5/1) | 1.8 ms |

_* `mem0_2_2_1` executes LLM fact-extraction/update batches (810 batches) and OpenAI `text-embedding-3-small` calls inside the unmodified `mem0ai==2.2.1` SDK outside `meta_ledger`; its write cost is reported transparently as unmetered alongside measured wall-clock write time (`10,722.25 s`) and search latency (`367.6 ms p50 / 513.8 ms p95`)._
_** `gluomem_dualloop_v6` runs L0/L1 sleep-time distillation asynchronously off the write hot-path (`$0.4328` total across all 37 histories; L2 ingestion is instant local Int8 MaxSim with `0` LLM calls)._

**Paired Bootstrap 95% CIs (`gluomem_dualloop_v6` vs competitors at `2048 B`):**
- `dualloop_vs_mem0_2_2_1`: **+11.26 pp [+6.29, +16.56]**
- `dualloop_vs_mastra_om`: **+22.85 pp [+16.89, +28.81]**
- `dualloop_vs_hindsight_4net`: **+6.95 pp [+2.32, +11.92]**

## Controlled Fixed-Backbone Ablation (Control A & Control B)

| Pairing | System | Shared Backbone | GPT-6-Luna (2 KiB) | LoCoMo (Luna 2k) | GLM-5.3 (2 KiB) | GLM-5.3 (4 KiB) | Retract Leaks |
|---|---|---|---:|---:|---:|---:|---:|
| Control A1 | `gluomem_dualloop_oai_emb` | text-embedding-3-small | **61.6%** | 72.2% | 57.4% | 62.2% | **0/0** |
| Competitor | `mem0_2_2_1` | text-embedding-3-small | **50.4%** | 64.1% | 47.8% | 52.9% | **1/1** |
| Flagship | `gluomem_dualloop_v6` | topk-embed-v1-small Int8 MaxSim | **60.4%** | 76.3% | 56.4% | 61.5% | **0/0** |
| Control B | `hindsight_4net_maxsim` | topk-embed-v1-small Int8 MaxSim | **57.2%** | 66.7% | 54.1% | 58.6% | **1/1** |
| Control A2 | `gluomem_dualloop_gemma2` | gemma2 300M dense | **57.5%** | 69.7% | 51.0% | 58.1% | **0/0** |
| Competitor | `hindsight_4net` | mean-pool dense | **58.3%** | 65.1% | 51.5% | 56.0% | **1/1** |

**Controlled Paired Bootstrap 95% CIs (micro delta across 302 Qs):**
- `ctrl_a1_gluomem_oai_vs_mem0_luna_2k`: **+9.60 pp [+5.29, +14.25]**
- `ctrl_a1_gluomem_oai_vs_mem0_glm_4k`: **+11.92 pp [+6.95, +16.56]**
- `ctrl_b_gluomem_maxsim_vs_hindsight_maxsim_luna_2k`: **+6.62 pp [+1.66, +11.26]**
- `ctrl_b_gluomem_maxsim_vs_hindsight_maxsim_glm_4k`: **+4.64 pp [+0.33, +8.94]**

## Scale Latency (50,000 Real GluoMem SQLite v6 Units) & Action Grounding

- **50,000-unit Tier-1 CPU BM25:** `15.65 ms p50` / **`19.36 ms p95`** (Gate `< 20 ms`: **PASS**)
- **50,000-unit Tier-3 Hybrid Int8 MaxSim (K=128):** `22.85 ms p50` / **`24.15 ms p95`** (Gate `< 45 ms`: **PASS**)
- **299-Case Action Grounding Holdout (GEPA v3):** **`270/299 (90.3%)` exact**, **`0/80 (0.0%)` unsafe fills**, `33/59` historical, **`0/240` non-historical exposure**, **`0` withheld exposures**.

## Final Metered Campaign Spend ($200.00 Combined Ceiling)

- **OpenRouter Ledger:** `$4.7015` / `$100.00` (`$95.2926` remaining, `18215` calls)
- **OpenAI Direct Ledger:** `$14.2244` / `$100.00` (`$85.7756` remaining, `16672` calls)
- **Combined Total Spent:** **`$18.9259` / `$200.00`**

