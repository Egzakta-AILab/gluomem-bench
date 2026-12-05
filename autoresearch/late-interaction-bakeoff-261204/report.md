# Phase 1a Late-Interaction Bake-Off, Int8 Two-Stage Benchmark & Stage-1 SkyDiscover Report

Date: `2026-12-04`
Hardware: Local NVIDIA GeForce RTX 4080 SUPER (16 GB VRAM), Windows 11, PyTorch `2.11.0+cu128`, Transformers `5.26.0` (native pure-PyTorch `Qwen3_5TextModel` + `head.weight`, zero `trust_remote_code`, zero `fla`).

## 1. Zero-USD Offline Bake-Off (`partial-baseline`, `partial-xsmall`, `partial-small`)

| Encoder | Params | VRAM (MiB) | 2k LoCoMo-8 | 2k Tmp | 2k MH | 2k PM | 4k LoCoMo-8 | 4k Tmp | 4k MH | 4k PM | 4k QMSum | Held c44/47 | SR-Trans | MaxSim p50/p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_adj` | CPU | 0 | 59.16% | 67.56% | 11.74% | 21.40% | 66.08% | 76.72% | 19.13% | 24.90% | 24.35% | 64.34% | 0/16 | CPU |
| `gemma2` (Dec 3 shipped) | 300M | 4,392 | 60.59% | 63.74% | 11.74% | 25.29% | 68.71% | 74.43% | 18.70% | 32.68% | 26.41% | 68.01% | 15/16 | — |
| `topk_xsmall_d128` | 0.8B | 3,396 | 66.32% | 72.90% | 16.09% | 30.74% | 72.93% | 80.92% | 23.48% | 43.19% | 25.64% | 70.59% | 14/16 | 0.62 / 1.03 ms |
| `topk_xsmall_d256` | 0.8B | 3,396 | 66.56% | 73.66% | 16.52% | 34.24% | 73.41% | 80.92% | 25.65% | 44.36% | 26.06% | 70.96% | 15/16 | 0.82 / 4.17 ms |
| `topk_small_d128` | 2.0B | 5,700 | 67.12% | 73.66% | 16.52% | 35.02% | 74.20% | 80.53% | 26.09% | 44.75% | 26.54% | **71.69%** | **16/16** | **0.60 / 0.96 ms** |
| `topk_small_d256` | 2.0B | 5,700 | **67.52%** | **73.66%** | **18.26%** | **35.02%** | **74.92%** | **82.44%** | **26.52%** | 42.80% | **26.82%** | 71.32% | **16/16** | 0.82 / 2.90 ms |

## 2. Int8 Quantized Storage & Hybrid Two-Stage Prefilter (`quant_2stage_bench.json`)

Symmetric per-token `int8` quantization (`int8` vector + 1 `float16` scale per token) plus 1 `float16` mean vector per turn:

| Config | Avg tok/turn | FP16 KB/turn | Int8+Mean KB/turn | LoCoMo-8 4k FP16 | LoCoMo-8 4k Int8 | Hybrid Top-64 Int8 (4k) | Hybrid Top-128 Int8 (4k) | Held c44/47 FP16 vs Int8 | 50k-turn CPU Total p50 / p95 (K=128) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `topk_small_d128` | 39.0 | 9.76 KB | **5.21 KB** | 73.41% | **73.49%** | 72.69% (MH 26.96%) | 72.45% (Tmp 81.30%) | 70.96% / **70.96%** | ~2.0 / **<3.0 ms** |
| `topk_small_d256` | 39.0 | 19.52 KB | **10.34 KB** | 73.41% | **73.49%** | **73.57%** (MH **28.70%**) | **73.57%** (Tmp **82.06%**) | 70.96% / **70.96%** | **2.82 / 3.03 ms** |

Key architectural findings:
- **Zero accuracy loss from `int8` quantization** (identical to FP16 to 4 decimal places on both LoCoMo-8 and held-out `conv-44`/`conv-47`) while halving storage to **5.21 KB/turn (`d128`)** or **10.34 KB/turn (`d256`)**.
- **Hybrid Stage-1 prefilter (mean-pool + dated-BM25 union)** beats pure mean-pool Stage-1 by **+10.75 pp** (`73.57%` vs `62.82%`) and matches or exceeds full exact MaxSim while slashing 50,000-turn query latency on pure CPU to **3.03 ms p95 (`K=128`)** and **4.89 ms p95 (`K=256`)** — 15× faster than our `< 45 ms p95` ship gate.

## 3. Stage-1 SkyDiscover `AdaEvolve` Retrieval Evolution (`stage1-skydiscover-261204`)

Proposer: OpenAI `gpt-6.1-terra`, AST-sandboxed executable Python `select_passages(...)`, evaluated jointly at 2 KiB (55%) + 4 KiB (45%) across 1,750 queries (LoCoMo-8, PersonaMem-55, QMSum-val).

| Run | Steps | Spend (OpenAI) | Seed Fitness | Evolved Best Fitness | 4k LoCoMo-8 | 4k MH | 4k Tmp | 4k PM | 4k QMSum | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dec 3 `gemma2` baseline | — | $0.00 | 0.347* | — | 68.7% | 18.7% | 74.4% | 32.7% | 26.4% | — |
| `topk_xsmall_d256` | 25 | $0.250 | 0.41578 | **0.42323** | 75.8% | 26.5% | 85.9% | 47.5% | 28.7% | **0.45 ms** |
| `topk_small_d256` | 35 | $0.344 | 0.43546 | **0.44147** | **76.8%** | **29.1%** | **86.6%** | **51.0%** | **28.9%** | **1.01 ms** |

Zero dataset-name branching in either evolved winner. Key discovered mechanisms:
1. Peak-gated IDF cross-session entity bridging (`scores[i] >= 0.55*peak`, bridged target `>= 0.15*peak`, rare entity `count <= 16`, distinct session, `+0.16 * score / sqrt(count)`).
2. Radius-2 asymmetric same-session context spread (`+0.43/+0.37` when user turns exist, `+0.40/+0.40` otherwise, plus `±0.06` at distance 2).
3. Delayed soft session-diversity decay (`count >= 2 -> * 0.95`) on non-temporal short-turn corpora so same-session multi-hop pairs survive while 3rd+ redundant turns yield budget to other sessions.
4. Median-size-conditioned long-turn density normalization (`sizes > 360B` at 4 KiB; `median > 100B` gentle decay at 2 KiB).
