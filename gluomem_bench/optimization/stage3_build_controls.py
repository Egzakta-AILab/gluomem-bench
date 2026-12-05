"""Stage-3 Controlled Fixed-Backbone Ablation Builder (Control A & Control B).

Isolates memory architecture gain vs. embedding/late-interaction backbone gain on the exact
37-history / 302-question Stage-3 Sealed Holdout cohort using bit-for-bit identical Dual-Loop
packing and Hindsight 4-way RRF code from ``stage3_build_systems.py``:

  - ``--mode control_a_oai``:
      ``gluomem_dualloop_oai_emb`` — GluoMem v6 Dual-Loop using Mem0's exact cloud
      single-vector embedder (OpenAI ``text-embedding-3-small``) for both L1 and L2.
  - ``--mode control_gpu``:
      ``gluomem_dualloop_gemma2``  — GluoMem v6 Dual-Loop using local single-vector
      ``google/embeddinggemma-2`` (300M dense) for both L1 and L2.
      ``hindsight_4net_maxsim``    — Hindsight 4-Network upgraded from mean-pool cosine to
      GluoMem's exact multi-vector ``topk-embed-v1-small`` Int8 MaxSim (d=256).
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from gluomem_bench.optimization.late_interaction_bakeoff import (
    GEMMA_REVISION,
    FastBM25,
    SingleVectorBackend,
    TopKMultiVectorBackend,
    maxsim_matrix_cuda,
    norm_maxsim_row,
)
from gluomem_bench.optimization.meta_ledger import load_api_key
from gluomem_bench.optimization.stage1_offline_eval import CharNGramBM25
from gluomem_bench.optimization.stage1_retrieval_primitives import extract_entities
from gluomem_bench.optimization.stage1_skydiscover import validate_and_compile
from gluomem_bench.optimization.stage2_sleep_distiller import format_obs_line
from gluomem_bench.optimization.stage3_build_systems import (
    DISTILL_CACHE,
    EVOLVED_POLICY_PATH,
    HINDSIGHT_CACHE,
    OUT_DIR,
    _pack_lines,
    _render_turns,
)
from gluomem_bench.optimization.stage3_cohort import load_stage3_cohort
from gluomem_bench.optimization.topk_quant_benchmark import dequantize_padded, quantize_int8


def _load_distilled(hid: str) -> dict[str, Any]:
    matches = sorted(DISTILL_CACHE.glob(f"{hid}_*.json"))
    if not matches:
        raise FileNotFoundError(f"No cached distilled file for {hid} in {DISTILL_CACHE}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def _norm_cos_row(row: np.ndarray) -> np.ndarray:
    arr = np.maximum(np.asarray(row, dtype=np.float64), 0.0)
    mx = float(arr.max()) if arr.size else 0.0
    return arr / mx if mx > 1e-12 else arr


def _openai_embed_texts(texts: list[str], api_key: str, *, batch_size: int = 128) -> tuple[np.ndarray, int]:
    """Embed texts with OpenAI text-embedding-3-small (L2-normalized float32 + token count)."""
    if not texts:
        return np.zeros((0, 1536), dtype=np.float32), 0
    vecs: list[list[float]] = []
    total_tok = 0
    for i in range(0, len(texts), batch_size):
        batch = [t[:8000] if t.strip() else "empty" for t in texts[i : i + batch_size]]
        payload = json.dumps({"model": "text-embedding-3-small", "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/embeddings",
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        total_tok += int((data.get("usage") or {}).get("total_tokens", 0))
        items = sorted(data["data"], key=lambda x: int(x["index"]))
        vecs.extend(it["embedding"] for it in items)
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return mat / norms, total_tok


def _build_dualloop_packets_for_history(
    h: dict[str, Any],
    *,
    evolved_fn: Any,
    drec: dict[str, Any],
    l2_sem_mat: np.ndarray,
    obs_sem_mat: np.ndarray | None,
) -> tuple[dict[str, str], dict[str, str], list[float]]:
    """Bit-for-bit identical GluoMem v6 Dual-Loop packing (swapping only semantic matrices)."""
    units = [u for u in h["units"] if not u.get("withdrawn")]
    qs = h["questions"]
    n_u = len(units)
    raw_texts = [u["text"] for u in units]
    dated_texts = [u["dated_text"] for u in units]
    sizes = np.array([u["size"] for u in units], dtype=np.int32)
    uents = [u["entities"] for u in units]
    skeys = [u["session_key"] for u in units]
    is_user = np.array([bool(u.get("is_user")) for u in units], dtype=bool)

    bm25_raw = FastBM25(raw_texts)
    bm25_dated = FastBM25(dated_texts)
    c4_bm25 = CharNGramBM25(dated_texts)

    prof_lines = list(drec.get("profile_updates") or [])
    prof_bm25 = FastBM25(prof_lines) if prof_lines else None
    obs_list = list(drec.get("observations") or [])
    obs_lines = [format_obs_line(o, compact=True) for o in obs_list]
    obs_bm25 = FastBM25(obs_lines) if obs_lines else None

    p2k: dict[str, str] = {}
    p4k: dict[str, str] = {}
    lats: list[float] = []

    for qi, q in enumerate(qs):
        qid = q["id"]
        intent = q["intent"]
        lex = bm25_raw.score(q["question"])
        lex_d = bm25_dated.score(q["question"])
        c4 = c4_bm25.score(q["question"])
        if float(lex.max()) > 0:
            lex = lex / float(lex.max())
        if float(lex_d.max()) > 0:
            lex_d = lex_d / float(lex_d.max())
        if float(c4.max()) > 0:
            c4 = c4 / float(c4.max())
        sem_l2 = _norm_cos_row(l2_sem_mat[qi])

        t0 = perf_counter()
        for budget, dest in ((2048, p2k), (4096, p4k)):
            p_picked: list[str] = []
            p_bytes = 0
            if prof_bm25 is not None:
                ps = prof_bm25.score(q["question"])
                p_lim = int(round(budget * 0.10))
                for pi in np.argsort(-ps, kind="stable"):
                    ii = int(pi)
                    if ps[ii] <= 0:
                        break
                    ln = f"- {prof_lines[ii]}"
                    b = len(ln.encode("utf-8")) + 1
                    if p_bytes + b <= p_lim:
                        p_picked.append(ln)
                        p_bytes += b
                    if len(p_picked) >= 4:
                        break

            o_picked: list[str] = []
            o_bytes = 0
            if obs_lines and obs_bm25 is not None and obs_sem_mat is not None:
                o_lim = int(round((budget - p_bytes) * 0.45))
                o_sem = _norm_cos_row(obs_sem_mat[qi])
                o_lex = obs_bm25.score(q["question"])
                if float(o_lex.max()) > 0:
                    o_lex = o_lex / float(o_lex.max())
                wo = 0.58 if intent.is_temporal else 0.76
                osc = wo * o_sem + (1.0 - wo) * o_lex
                o_idxs: list[int] = []
                for oi in np.argsort(-osc, kind="stable"):
                    ii = int(oi)
                    if osc[ii] <= 0:
                        break
                    b = len(obs_lines[ii].encode("utf-8")) + 1
                    if o_bytes + b <= o_lim:
                        o_idxs.append(ii)
                        o_bytes += b
                o_idxs.sort()
                o_picked = [obs_lines[ii] for ii in o_idxs]

            phdr = "=== PROFILE ===\n" if p_picked else ""
            ohdr = "=== OBSERVATIONS ===\n" if o_picked else ""
            vhdr = "=== TRANSCRIPT ===\n"
            ovh = len(phdr.encode()) + len(ohdr.encode()) + len(vhdr.encode())
            rem = max(0, budget - p_bytes - o_bytes - ovh)
            v_txt = ""
            if rem >= 120 and n_u > 0:
                v_idxs = evolved_fn(
                    h["family"], intent, lex, lex_d, c4, sem_l2, sizes, uents, skeys, is_user, rem
                )
                v_txt = _render_turns(units, v_idxs, rem)
            parts = []
            if p_picked:
                parts.append(phdr + "\n".join(p_picked) + "\n")
            if o_picked:
                parts.append(ohdr + "\n".join(o_picked) + "\n")
            if v_txt.strip():
                parts.append(vhdr + v_txt)
            full = "".join(parts)
            raw_b = full.encode("utf-8")
            if len(raw_b) > budget:
                full = raw_b[:budget].decode("utf-8", errors="ignore")
            dest[qid] = full
        lats.append((perf_counter() - t0) * 1000.0)

    return p2k, p4k, lats


def _save_bundle(
    name: str,
    track: str,
    write_usd: float,
    write_s: float,
    lats: list[float],
    p2k: dict[str, str],
    p4k: dict[str, str],
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "system": name,
        "track": track,
        "n_questions": len(p2k),
        "write_usd": round(write_usd, 6),
        "write_s": round(write_s, 2),
        "search_p50_ms": round(float(np.percentile(lats, 50)), 3) if lats else 0.0,
        "search_p95_ms": round(float(np.percentile(lats, 95)), 3) if lats else 0.0,
        "packets": {"2048": p2k, "4096": p4k},
    }
    out_p = OUT_DIR / f"{name}.json"
    out_p.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Saved {name}] track={track} Qs={len(p2k)} write_usd=${write_usd:.4f} "
        f"p50={bundle['search_p50_ms']}ms p95={bundle['search_p95_ms']}ms",
        flush=True,
    )


def run_control_a_oai() -> None:
    """Control A1: GluoMem v6 Dual-Loop + OpenAI text-embedding-3-small (Mem0's exact embedder)."""
    cohort = load_stage3_cohort()
    evolved_fn = validate_and_compile(EVOLVED_POLICY_PATH.read_text(encoding="utf-8"))
    api_key = load_api_key("OPENAI_API_KEY")

    p2k: dict[str, str] = {}
    p4k: dict[str, str] = {}
    lats: list[float] = []
    distill_usd = 0.0
    total_emb_tok = 0
    t_start = perf_counter()

    print(f"[Control A1: GluoMem v6 + text-embedding-3-small] Embedding {len(cohort)} histories...", flush=True)
    for idx, h in enumerate(cohort, 1):
        hid = h["history_id"]
        drec = _load_distilled(hid)
        distill_usd += float(drec.get("total_cost_usd", 0.0))

        units = [u for u in h["units"] if not u.get("withdrawn")]
        qs = h["questions"]
        obs_lines = [format_obs_line(o, compact=True) for o in drec.get("observations") or []]

        q_vecs, tok_q = _openai_embed_texts([q["question"] for q in qs], api_key)
        d_vecs, tok_d = _openai_embed_texts([u["text"] for u in units], api_key)
        total_emb_tok += tok_q + tok_d
        l2_sem = q_vecs @ d_vecs.T

        obs_sem = None
        if obs_lines:
            o_vecs, tok_o = _openai_embed_texts(obs_lines, api_key)
            total_emb_tok += tok_o
            obs_sem = q_vecs @ o_vecs.T

        h2, h4, hl = _build_dualloop_packets_for_history(
            h, evolved_fn=evolved_fn, drec=drec, l2_sem_mat=l2_sem, obs_sem_mat=obs_sem
        )
        p2k.update(h2)
        p4k.update(h4)
        lats.extend(hl)
        if idx % 10 == 0 or idx == len(cohort):
            print(f"  [Control A1 {idx}/{len(cohort)}] {hid} cum_emb_tok={total_emb_tok}", flush=True)

    emb_usd = (total_emb_tok / 1_000_000.0) * 0.02
    _save_bundle(
        "gluomem_dualloop_oai_emb",
        "A-Ctrl",
        distill_usd + emb_usd,
        perf_counter() - t_start,
        lats,
        p2k,
        p4k,
    )


def run_control_gpu() -> None:
    """Control A2 (GluoMem v6 + Gemma2 dense) & Control B (Hindsight 4-Net + TopK Int8 MaxSim)."""
    cohort = load_stage3_cohort()
    evolved_fn = validate_and_compile(EVOLVED_POLICY_PATH.read_text(encoding="utf-8"))

    # --- Control A2: GluoMem v6 Dual-Loop + Gemma2 300M single-vector ---
    print(f"[Control A2: GluoMem v6 + Gemma2 dense] Encoding {len(cohort)} histories...", flush=True)
    gemma = SingleVectorBackend("gemma2", "google/embeddinggemma-2", revision=GEMMA_REVISION)
    g_p2k: dict[str, str] = {}
    g_p4k: dict[str, str] = {}
    g_lats: list[float] = []
    distill_usd = 0.0

    for idx, h in enumerate(cohort, 1):
        hid = h["history_id"]
        drec = _load_distilled(hid)
        distill_usd += float(drec.get("total_cost_usd", 0.0))
        units = [u for u in h["units"] if not u.get("withdrawn")]
        qs = h["questions"]
        obs_lines = [format_obs_line(o, compact=True) for o in drec.get("observations") or []]

        q_vecs, _ = gemma.encode([q["question"] for q in qs], is_query=True)
        d_vecs, _ = gemma.encode([u["text"] for u in units], is_query=False)
        l2_sem = q_vecs @ d_vecs.T

        obs_sem = None
        if obs_lines:
            o_vecs, _ = gemma.encode(obs_lines, is_query=False)
            obs_sem = q_vecs @ o_vecs.T

        h2, h4, hl = _build_dualloop_packets_for_history(
            h, evolved_fn=evolved_fn, drec=drec, l2_sem_mat=l2_sem, obs_sem_mat=obs_sem
        )
        g_p2k.update(h2)
        g_p4k.update(h4)
        g_lats.extend(hl)
        if idx % 10 == 0 or idx == len(cohort):
            print(f"  [Control A2 {idx}/{len(cohort)}] {hid}", flush=True)
    gemma.unload()
    _save_bundle("gluomem_dualloop_gemma2", "A-Ctrl", distill_usd, 0.0, g_lats, g_p2k, g_p4k)

    # --- Control B: Hindsight 4-Net + topk-embed-v1-small Int8 MaxSim (d=256) ---
    print(f"[Control B: Hindsight 4-Net + TopK Int8 MaxSim] Encoding {len(cohort)} histories...", flush=True)
    topk = TopKMultiVectorBackend("topk_small", "topk-io/topk-embed-v1-small", max_dim=256)
    hs_p2k: dict[str, str] = {}
    hs_p4k: dict[str, str] = {}
    hs_lats: list[float] = []
    hs_write_usd = 0.0
    hs_write_s = 0.0

    for idx, h in enumerate(cohort, 1):
        hid = h["history_id"]
        hrec = json.loads((HINDSIGHT_CACHE / f"{hid}.json").read_text(encoding="utf-8"))
        hs_write_usd += float(hrec.get("write_usd", 0.0))
        hs_write_s += float(hrec.get("write_s", 0.0))
        hs_mems = list(hrec.get("memories") or [])
        hs_lines = [
            f"[{m['network'].upper()}{' ' + m['event_date'] if m.get('event_date') else ''}] {m['text']}"
            for m in hs_mems
        ]
        qs = h["questions"]

        hs_bm25 = FastBM25(hs_lines) if hs_lines else None
        hs_sem_raw = None
        if hs_lines:
            q_mats, _ = topk.encode([q["question"] for q in qs], is_query=True)
            h_mats, _ = topk.encode(hs_lines, is_query=False)
            hq, hs_s = quantize_int8(h_mats, 256)
            h_pad, h_mask = dequantize_padded(hq, hs_s, 256)
            hs_sem_raw, _ = maxsim_matrix_cuda(q_mats, h_pad, h_mask, 256)

        for qi, q in enumerate(qs):
            qid = q["id"]
            intent = q["intent"]
            q_ents = extract_entities(q["question"])
            t0 = perf_counter()
            for budget, dest in ((2048, hs_p2k), (4096, hs_p4k)):
                if not hs_lines or hs_bm25 is None or hs_sem_raw is None:
                    dest[qid] = ""
                    continue
                n_h = len(hs_lines)
                sem_h = norm_maxsim_row(hs_sem_raw[qi])
                lex_h = hs_bm25.score(q["question"])
                ent_h = np.array(
                    [
                        len(q_ents & set(m["entities"])) / max(1, len(q_ents)) if q_ents else 0.0
                        for m in hs_mems
                    ],
                    dtype=np.float64,
                )
                tmp_h = np.array(
                    [1.0 if (intent.is_temporal and m.get("event_date")) else 0.0 for m in hs_mems],
                    dtype=np.float64,
                )
                rrf = np.zeros(n_h, dtype=np.float64)
                for lane, wt in ((sem_h, 1.2), (lex_h, 1.0), (ent_h, 0.8), (tmp_h, 0.5)):
                    if float(lane.max()) <= 0:
                        continue
                    for rank, ii in enumerate(np.argsort(-lane, kind="stable"), 1):
                        if lane[int(ii)] > 0:
                            rrf[int(ii)] += wt / (60.0 + rank)
                chosen_h: list[int] = []
                used_h = 0
                for hi in np.argsort(-rrf, kind="stable"):
                    ii = int(hi)
                    b = len(hs_lines[ii].encode("utf-8")) + 1
                    if used_h + b <= budget:
                        chosen_h.append(ii)
                        used_h += b
                chosen_h.sort()
                dest[qid] = _pack_lines([hs_lines[ii] for ii in chosen_h], budget)
            hs_lats.append((perf_counter() - t0) * 1000.0)
        if idx % 10 == 0 or idx == len(cohort):
            print(f"  [Control B {idx}/{len(cohort)}] {hid} mems={len(hs_lines)}", flush=True)

    topk.unload()
    _save_bundle("hindsight_4net_maxsim", "B-Ctrl", hs_write_usd, hs_write_s, hs_lats, hs_p2k, hs_p4k)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["control_a_oai", "control_gpu"], required=True)
    args = parser.parse_args()
    if args.mode == "control_a_oai":
        run_control_a_oai()
    else:
        run_control_gpu()


if __name__ == "__main__":
    main()
