"""Zero-USD GPU/CPU benchmark for int8 quantized MaxSim & hybrid 2-stage prefilter K=64..256.

Evaluates on LoCoMo-8 + held-out conv-44/conv-47:
  1. FP32/FP16 exact full MaxSim vs Int8 per-token quantized MaxSim (d128 & d256)
  2. Two-stage prefilter recall: mean-pool-only vs hybrid (mean-pool + BM25) at K=64, 128, 192, 256
  3. Exact KB/turn storage & 50,000-turn rerank latency (CPU numpy & GPU CUDA)
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any

import numpy as np

from gluomem_bench.optimization.late_interaction_bakeoff import (
    FastBM25,
    TopKMultiVectorBackend,
    load_locomo_histories,
    maxsim_matrix_cuda,
    pack_turns,
    slice_and_norm,
)
from gluomem_bench.optimization.stage1_retrieval_primitives import (
    extract_resolved_dates,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "gluomem-bench/autoresearch/late-interaction-bakeoff-261204/quant_2stage_bench.json"


def quantize_int8(mats: list[np.ndarray], dim: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Symmetric per-token int8 quantization with float16 scale per token."""
    q_list: list[np.ndarray] = []
    s_list: list[np.ndarray] = []
    for m in mats:
        sub = m[:, :dim].astype(np.float32)
        norms = np.linalg.norm(sub, axis=-1, keepdims=True)
        sub = sub / np.where(norms > 1e-8, norms, 1.0)
        scales = np.max(np.abs(sub), axis=-1, keepdims=True)
        scales = np.where(scales > 1e-8, scales, 1.0)
        q = np.clip(np.round(sub / scales * 127.0), -127, 127).astype(np.int8)
        q_list.append(q)
        s_list.append((scales[:, 0] / 127.0).astype(np.float16))
    return q_list, s_list


def dequantize_padded(
    q_list: list[np.ndarray], s_list: list[np.ndarray], dim: int
) -> tuple[np.ndarray, np.ndarray]:
    n = len(q_list)
    max_len = max(q.shape[0] for q in q_list)
    padded = np.zeros((n, max_len, dim), dtype=np.float32)
    mask = np.zeros((n, max_len), dtype=np.bool_)
    for i, (q, s) in enumerate(zip(q_list, s_list, strict=True)):
        t = q.shape[0]
        padded[i, :t] = q.astype(np.float32) * s.astype(np.float32)[:, None]
        mask[i, :t] = True
    return padded, mask


def cpu_maxsim_rerank_int8(
    q_mat: np.ndarray,
    cand_indices: np.ndarray,
    d_q_list: list[np.ndarray],
    d_s_list: list[np.ndarray],
    dim: int,
) -> np.ndarray:
    """Pure CPU NumPy int8-dequantized MaxSim over ``cand_indices``."""
    qv = q_mat[:, :dim].astype(np.float32)
    qnorms = np.linalg.norm(qv, axis=-1, keepdims=True)
    qv = qv / np.where(qnorms > 1e-8, qnorms, 1.0)
    out = np.empty(len(cand_indices), dtype=np.float32)
    for pos, idx in enumerate(cand_indices):
        dq = d_q_list[int(idx)]
        ds = d_s_list[int(idx)].astype(np.float32)
        # (T_q, D) @ (D, T_d) -> (T_q, T_d), multiply columns by ds
        sims = (qv @ dq.astype(np.float32).T) * ds[None, :]
        out[pos] = float(sims.max(axis=1).mean())
    return out


def eval_split(
    histories: dict[str, Any],
    questions: dict[str, list[dict[str, Any]]],
    enc_docs: dict[str, list[np.ndarray]],
    enc_qs: dict[str, list[np.ndarray]],
    *,
    cids: list[str],
    dim: int,
) -> dict[str, Any]:
    res: dict[str, dict[str, list[float]]] = {
        "fp16_full_4k": {"all": [], "tmp": [], "mh": []},
        "int8_full_4k": {"all": [], "tmp": [], "mh": []},
        "fp16_full_2k": {"all": [], "tmp": [], "mh": []},
        "int8_full_2k": {"all": [], "tmp": [], "mh": []},
    }
    for k in (64, 128, 192, 256):
        res[f"mean_top{k}_int8_4k"] = {"all": [], "tmp": [], "mh": []}
        res[f"hybrid_top{k}_int8_4k"] = {"all": [], "tmp": [], "mh": []}
        res[f"hybrid_top{k}_int8_2k"] = {"all": [], "tmp": [], "mh": []}

    cpu_lat_128: list[float] = []
    cpu_lat_256: list[float] = []
    token_counts: list[int] = []

    for cid in cids:
        units = histories[cid]
        qs = questions[cid]
        bm25 = FastBM25([u.text for u in units])
        def _anchor(t: str) -> date | None:
            if t.startswith("[") and len(t) >= 12 and t[11] == "]":
                try:
                    return date.fromisoformat(t[1:11])
                except ValueError:
                    return None
            return None

        bm25_dated = FastBM25(
            [
                f"{u.text} {' '.join(extract_resolved_dates(u.text, _anchor(u.text)))}".strip()
                for u in units
            ]
        )
        d_mats = enc_docs[cid]
        q_mats = enc_qs[cid]
        token_counts.extend(m.shape[0] for m in d_mats)

        d_pad_fp, d_mask_fp, d_means = slice_and_norm(d_mats, dim)
        q_pad_fp, _, q_means = slice_and_norm(q_mats, dim)
        del q_pad_fp
        fp_scores, _ = maxsim_matrix_cuda(q_mats, d_pad_fp, d_mask_fp, dim)

        d_q, d_s = quantize_int8(d_mats, dim)
        d_pad_i8, d_mask_i8 = dequantize_padded(d_q, d_s, dim)
        i8_scores, _ = maxsim_matrix_cuda(q_mats, d_pad_i8, d_mask_i8, dim)

        mean_sims = q_means @ d_means.T

        for qi, q in enumerate(qs):
            lex = bm25.score(q["query"])
            lex_max = float(lex.max())
            if lex_max > 0:
                lex = lex / lex_max
            lex_d = bm25_dated.score(q["query"])
            ld_max = float(lex_d.max())
            if ld_max > 0:
                lex_d = lex_d / ld_max

            ev = q["evidence"]
            task = q["task"]

            def _record(name: str, sem_vec: np.ndarray, budget: int, w: float) -> None:
                sel = pack_turns(units, lex, sem_vec, weight=w, budget=budget)
                hit = 1.0 if ev.issubset(sel) else 0.0
                res[name]["all"].append(hit)
                if task == "temporal":
                    res[name]["tmp"].append(hit)
                elif task == "multi-hop":
                    res[name]["mh"].append(hit)

            _record("fp16_full_4k", fp_scores[qi], 4096, 0.70)
            _record("int8_full_4k", i8_scores[qi], 4096, 0.70)
            _record("fp16_full_2k", fp_scores[qi], 2048, 0.90)
            _record("int8_full_2k", i8_scores[qi], 2048, 0.90)

            n = len(units)
            for k in (64, 128, 192, 256):
                kk = min(k, n)
                # Mean-pool-only Stage 1
                m_top = np.argpartition(-mean_sims[qi], kk - 1)[:kk]
                s_mean = np.full(n, -1.0, dtype=np.float32)
                s_mean[m_top] = i8_scores[qi, m_top]
                _record(f"mean_top{k}_int8_4k", s_mean, 4096, 0.70)

                # Hybrid Stage 1: union of top 0.65*K mean-pool + top 0.65*K dated-BM25, capped at K
                km = min(n, max(1, int(round(kk * 0.70))))
                kl = min(n, max(1, int(round(kk * 0.50))))
                top_m = np.argsort(-mean_sims[qi])[:km]
                top_l = np.argsort(-lex_d)[:kl]
                seen: list[int] = []
                seen_set: set[int] = set()
                for idx in list(top_m) + list(top_l):
                    ii = int(idx)
                    if ii not in seen_set:
                        seen_set.add(ii)
                        seen.append(ii)
                    if len(seen) >= kk:
                        break
                cand = np.array(seen, dtype=np.int64)
                s_hyb = np.full(n, -1.0, dtype=np.float32)
                s_hyb[cand] = i8_scores[qi, cand]
                _record(f"hybrid_top{k}_int8_4k", s_hyb, 4096, 0.70)
                _record(f"hybrid_top{k}_int8_2k", s_hyb, 2048, 0.90)

                if k == 128 and len(cpu_lat_128) < 100:
                    t0 = perf_counter()
                    _ = cpu_maxsim_rerank_int8(q_mats[qi], cand, d_q, d_s, dim)
                    cpu_lat_128.append((perf_counter() - t0) * 1000.0)
                elif k == 256 and len(cpu_lat_256) < 100:
                    t0 = perf_counter()
                    _ = cpu_maxsim_rerank_int8(q_mats[qi], cand, d_q, d_s, dim)
                    cpu_lat_256.append((perf_counter() - t0) * 1000.0)

    avg_toks = fmean(token_counts)
    fp16_kb = (avg_toks * dim * 2) / 1024.0
    int8_kb = (avg_toks * (dim + 2)) / 1024.0  # int8 vectors + float16 scale per token
    mean_kb = (dim * 2) / 1024.0  # float16 mean vector

    summary = {
        "dim": dim,
        "avg_tokens_per_turn": round(avg_toks, 1),
        "storage_kb_per_turn_fp16": round(fp16_kb, 2),
        "storage_kb_per_turn_int8_plus_mean": round(int8_kb + mean_kb, 2),
        "cpu_rerank_k128_p50_ms": round(float(np.percentile(cpu_lat_128, 50)), 2) if cpu_lat_128 else 0.0,
        "cpu_rerank_k128_p95_ms": round(float(np.percentile(cpu_lat_128, 95)), 2) if cpu_lat_128 else 0.0,
        "cpu_rerank_k256_p50_ms": round(float(np.percentile(cpu_lat_256, 50)), 2) if cpu_lat_256 else 0.0,
        "cpu_rerank_k256_p95_ms": round(float(np.percentile(cpu_lat_256, 95)), 2) if cpu_lat_256 else 0.0,
        "metrics": {
            name: {
                "all": round(fmean(d["all"]), 4),
                "tmp": round(fmean(d["tmp"]), 4) if d["tmp"] else 0.0,
                "mh": round(fmean(d["mh"]), 4) if d["mh"] else 0.0,
            }
            for name, d in res.items()
        },
    }
    return summary


def bench_50k_stage1_plus_rerank(dim: int) -> dict[str, Any]:
    """Synthetic 50,000-turn Stage-1 mean-pool matmul + K=128/256 CPU int8 MaxSim latency."""
    rng = np.random.default_rng(42)
    n = 50_000
    d_means = rng.standard_normal((n, dim)).astype(np.float32)
    d_means /= np.linalg.norm(d_means, axis=1, keepdims=True)
    # 256 dummy turns of 45 tokens each for int8 rerank
    d_q = [rng.integers(-127, 127, size=(45, dim), dtype=np.int8) for _ in range(256)]
    d_s = [np.full(45, 0.01, dtype=np.float16) for _ in range(256)]
    q_mean = rng.standard_normal(dim).astype(np.float32)
    q_mean /= np.linalg.norm(q_mean)
    q_mat = rng.standard_normal((16, dim)).astype(np.float32)

    lat_s1: list[float] = []
    lat_total_128: list[float] = []
    lat_total_256: list[float] = []
    for _ in range(40):
        t0 = perf_counter()
        sims = d_means @ q_mean
        top128 = np.argpartition(-sims, 127)[:128]
        t1 = perf_counter()
        _ = cpu_maxsim_rerank_int8(q_mat, np.arange(128), d_q, d_s, dim)
        t2 = perf_counter()
        _ = cpu_maxsim_rerank_int8(q_mat, np.arange(256), d_q, d_s, dim)
        t3 = perf_counter()
        del top128
        lat_s1.append((t1 - t0) * 1000.0)
        lat_total_128.append((t2 - t0) * 1000.0)
        lat_total_256.append(((t1 - t0) + (t3 - t2)) * 1000.0)
    return {
        "n_turns": n,
        "dim": dim,
        "stage1_mean_50k_p50_ms": round(float(np.percentile(lat_s1, 50)), 2),
        "stage1_mean_50k_p95_ms": round(float(np.percentile(lat_s1, 95)), 2),
        "total_cpu_50k_k128_p50_ms": round(float(np.percentile(lat_total_128, 50)), 2),
        "total_cpu_50k_k128_p95_ms": round(float(np.percentile(lat_total_128, 95)), 2),
        "total_cpu_50k_k256_p50_ms": round(float(np.percentile(lat_total_256, 50)), 2),
        "total_cpu_50k_k256_p95_ms": round(float(np.percentile(lat_total_256, 95)), 2),
    }


def main() -> None:
    histories, questions = load_locomo_histories()
    cids_8 = sorted(cid for cid in histories if cid not in {"conv-44", "conv-47"})
    cids_held = ["conv-44", "conv-47"]

    backend = TopKMultiVectorBackend("topk_small", "topk-io/topk-embed-v1-small", max_dim=256)
    enc_docs: dict[str, list[np.ndarray]] = {}
    enc_qs: dict[str, list[np.ndarray]] = {}
    for cid in cids_8 + cids_held:
        enc_docs[cid], _ = backend.encode([u.text for u in histories[cid]], is_query=False)
        enc_qs[cid], _ = backend.encode([q["query"] for q in questions[cid]], is_query=True)
    backend.unload()

    out: dict[str, Any] = {}
    for dim in (128, 256):
        out[f"topk_small_d{dim}"] = {
            "locomo_8": eval_split(histories, questions, enc_docs, enc_qs, cids=cids_8, dim=dim),
            "conv44_47": eval_split(histories, questions, enc_docs, enc_qs, cids=cids_held, dim=dim),
            "scale_50k_cpu": bench_50k_stage1_plus_rerank(dim),
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
