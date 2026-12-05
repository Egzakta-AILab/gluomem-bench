"""Stage-3 Packet Builder for Track A (4 GluoMem tiers) + Track B (Mastra OM & Hindsight 4-Net).

Builds frozen, strictly budget-enforced (2048 B & 4096 B) evidence packets across all 37
Stage-3 Sealed Holdout histories (302 unseen Qs) with exact write USD TCO and retrieval p50/p95 ms:

  Track A (GluoMem internal ablation ladder):
    1. ``gluomem_cpu_bm25``       — Tier 1 CPU BM25 + EN/SR date anchoring ($0 write, $0 GPU)
    2. ``gluomem_gemma2_dec3``    — Dec 3 shipped EmbeddingGemma2 single-vector baseline
    3. ``gluomem_topk_l2_evolved``— Tier 3 Native topk-embed-v1-small Int8 MaxSim + Evolved Ranker
    4. ``gluomem_dualloop_v6``    — Full v6 Dual-Loop (L0 Profile + L1 Sleep-Time + L2 Int8 MaxSim)

  Track B (Competitors alongside real mem0_2_2_1):
    5. ``mastra_om``              — Mastra Observational Memory (Observer -> Reflector rolling log)
    6. ``hindsight_4net``         — Hindsight 4-Network (world/experience/opinion/observation + RRF)
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    slice_and_norm,
)
from gluomem_bench.optimization.meta_ledger import MetaLLMClient, open_campaign_ledgers
from gluomem_bench.optimization.stage1_offline_eval import CharNGramBM25
from gluomem_bench.optimization.stage1_retrieval_primitives import extract_entities
from gluomem_bench.optimization.stage1_skydiscover import validate_and_compile
from gluomem_bench.optimization.stage2_sleep_distiller import (
    SEED_DISTILLER_PROMPT,
    distill_history,
    format_obs_line,
)
from gluomem_bench.optimization.stage3_cohort import load_stage3_cohort
from gluomem_bench.optimization.topk_quant_benchmark import dequantize_padded, quantize_int8

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "tmp/stage3-packets"
DISTILL_CACHE = ROOT / "tmp/stage3-caches/distilled"
MASTRA_CACHE = ROOT / "tmp/stage3-caches/mastra_om"
HINDSIGHT_CACHE = ROOT / "tmp/stage3-caches/hindsight_4net"
EVOLVED_POLICY_PATH = (
    ROOT / "gluomem-bench/autoresearch/stage1-skydiscover-261204/topk_small_d256/best_policy.py"
)

MASTRA_OBSERVER_PROMPT = """You are Mastra's Observational Memory Observer agent. Convert ONE conversation segment into a chronological list of concise, dated observation bullet points.
Rules:
- Each bullet starts with a priority tag [HIGH] or [MED] and the date (if known), followed by a crisp self-contained fact, preference, decision, or update.
- Resolve pronouns to explicit speaker names and resolve relative dates against the session date.
- Preserve updates and state changes chronologically.
Return ONLY a valid JSON object: {"observations": ["[HIGH] (YYYY-MM-DD) ...", ...]}"""

MASTRA_REFLECTOR_PROMPT = """You are Mastra's Observational Memory Reflector agent. Consolidate and compress a chronological observation log to stay within a compact context window while retaining the highest-value facts, preferences, dates, entities, and updates.
Merge redundant bullets, supersede outdated facts cleanly (while noting prior states only briefly if historically notable), and keep every line dense and self-contained.
Return ONLY a valid JSON object: {"reflected_log": ["[HIGH] (YYYY-MM-DD) ...", ...]}"""

HINDSIGHT_4NET_PROMPT = """You are Hindsight's structured 4-network memory extractor. Given ONE conversation segment, extract structured memory nodes across 4 typed networks:
1. "world": objective facts, events, dates, locations, project states
2. "experience": actions taken, meetings held, past episodes, changes/updates
3. "opinion": user/speaker preferences, likes, dislikes, habits, recommendations, constraints
4. "observation": synthesized cross-turn entity relationships or implicit traits

Resolve every pronoun to explicit names and resolve every relative date to an absolute calendar date using the session date.
Return ONLY a valid JSON object:
{"memories": [{"network": "world|experience|opinion|observation", "text": "Concise self-contained statement", "entities": ["Name1"], "event_date": "YYYY-MM-DD or null"}]}"""


def _extract_json(text: str) -> dict[str, Any]:
    raw = text.strip()
    if "```" in raw:
        m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.DOTALL | re.IGNORECASE)
        if m:
            raw = m.group(1)
    s = raw.find("{")
    e = raw.rfind("}")
    if s == -1 or e == -1 or e <= s:
        raise ValueError("No JSON object found")
    return json.loads(raw[s : e + 1])


def _pack_lines(lines: list[str], budget: int) -> str:
    chosen: list[str] = []
    used = 0
    for line in lines:
        clean = " ".join(str(line).split()).strip()
        if not clean:
            continue
        b = len(clean.encode("utf-8")) + 1
        if used + b <= budget:
            chosen.append(clean)
            used += b
    return "\n".join(chosen) + ("\n" if chosen else "")


def _render_turns(units: list[dict[str, Any]], idxs: list[int], budget: int) -> str:
    chosen: list[str] = []
    used = 0
    for i in sorted(set(idxs)):
        u = units[i]
        line = u["text"]
        iso_dates = [d for d in u.get("resolved_dates", ()) if len(d) == 10 and d[4] == "-"]
        if iso_dates:
            cand = f"{line} (ref dates: {', '.join(iso_dates[:2])})"
            if used + len(cand.encode("utf-8")) + 1 <= budget:
                line = cand
        b = len(line.encode("utf-8")) + 1
        if used + b <= budget:
            chosen.append(line)
            used += b
    return "\n".join(chosen) + ("\n" if chosen else "")


def _group_sessions_capped(
    units: list[dict[str, Any]], max_chars: int = 5500
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    cur_key: str | None = None
    cur_turns: list[dict[str, Any]] = []
    cur_chars = 0
    for u in units:
        sk = str(u["session_key"])
        tlen = len(u["text"])
        if cur_turns and (sk != cur_key or cur_chars + tlen > max_chars):
            groups.append(
                {
                    "session_key": f"{cur_key}#{len(groups)}",
                    "session_date": cur_turns[0].get("session_date", ""),
                    "turns": cur_turns,
                }
            )
            cur_turns = []
            cur_chars = 0
        cur_key = sk
        cur_turns.append(u)
        cur_chars += tlen
    if cur_turns:
        groups.append(
            {
                "session_key": f"{cur_key}#{len(groups)}",
                "session_date": cur_turns[0].get("session_date", ""),
                "turns": cur_turns,
            }
        )
    return groups


def _run_mastra_om_history(hist: dict[str, Any], client: MetaLLMClient) -> dict[str, Any]:
    hid = hist["history_id"]
    ckpt = MASTRA_CACHE / f"{hid}.json"
    if ckpt.is_file():
        return json.loads(ckpt.read_text(encoding="utf-8"))

    # Mastra OM ingests the stream chronologically (no cryptographic witness-offset retraction)
    sessions = _group_sessions_capped(hist["units"], max_chars=5500)
    t0 = perf_counter()
    obs_all: list[str] = []
    total_usd = 0.0

    def _observe(sess: dict[str, Any]) -> tuple[str, list[str], float]:
        lines = [f"({t['uid']}) {t['text'][:800]}" for t in sess["turns"]]
        msgs = [
            {"role": "system", "content": MASTRA_OBSERVER_PROMPT},
            {
                "role": "user",
                "content": f"Session date: {sess['session_date']}\nTranscript:\n"
                + "\n".join(lines),
            },
        ]
        try:
            resp = client.complete(
                msgs,
                stage=f"mastra_obs_{hid}",
                max_output_tokens=2048,
                temperature=0.0,
                json_mode=True,
                reasoning_effort="none",
            )
            obj = _extract_json(resp.text)
            items = [str(x).strip() for x in (obj.get("observations") or []) if str(x).strip()]
            return sess["session_key"], items, resp.cost_usd
        except Exception:
            return sess["session_key"], [], 0.0

    by_sk: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_observe, s) for s in sessions]
        for fut in as_completed(futs):
            sk, items, cost = fut.result()
            by_sk[sk] = items
            total_usd += cost
    for s in sessions:
        obs_all.extend(by_sk.get(s["session_key"], []))

    # Reflector pass if observation log exceeds 3,800 bytes (Mastra's rolling compression step!)
    reflected = list(obs_all)
    if sum(len(x.encode("utf-8")) + 1 for x in obs_all) > 3800:
        # Cap reflector input cleanly
        log_text = "\n".join(obs_all[:180])
        msgs = [
            {"role": "system", "content": MASTRA_REFLECTOR_PROMPT},
            {"role": "user", "content": f"Chronological observation log:\n{log_text}"},
        ]
        resp = client.complete(
            msgs,
            stage=f"mastra_reflect_{hid}",
            max_output_tokens=2500,
            temperature=0.0,
            json_mode=True,
            reasoning_effort="none",
        )
        total_usd += resp.cost_usd
        try:
            obj = _extract_json(resp.text)
            cand = [str(x).strip() for x in (obj.get("reflected_log") or []) if str(x).strip()]
            if cand:
                reflected = cand
        except Exception:
            pass

    rec = {
        "history_id": hid,
        "observations": obs_all,
        "reflected_log": reflected,
        "write_usd": round(total_usd, 6),
        "write_s": round(perf_counter() - t0, 3),
    }
    MASTRA_CACHE.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def _run_hindsight_4net_history(hist: dict[str, Any], client: MetaLLMClient) -> dict[str, Any]:
    hid = hist["history_id"]
    ckpt = HINDSIGHT_CACHE / f"{hid}.json"
    if ckpt.is_file():
        return json.loads(ckpt.read_text(encoding="utf-8"))

    sessions = _group_sessions_capped(hist["units"], max_chars=5500)
    t0 = perf_counter()
    total_usd = 0.0

    def _extract(sess: dict[str, Any]) -> tuple[str, list[dict[str, Any]], float]:
        lines = [f"({t['uid']}) {t['text'][:800]}" for t in sess["turns"]]
        msgs = [
            {"role": "system", "content": HINDSIGHT_4NET_PROMPT},
            {
                "role": "user",
                "content": f"Session date: {sess['session_date']}\nTranscript:\n"
                + "\n".join(lines),
            },
        ]
        try:
            resp = client.complete(
                msgs,
                stage=f"hindsight_ext_{hid}",
                max_output_tokens=2500,
                temperature=0.0,
                json_mode=True,
                reasoning_effort="none",
            )
            cost = resp.cost_usd
        except Exception:
            return sess["session_key"], [], 0.0
        items: list[dict[str, Any]] = []
        try:
            obj = _extract_json(resp.text)
            for raw in obj.get("memories") or []:
                if not isinstance(raw, dict):
                    continue
                txt = str(raw.get("text") or "").strip()
                if not txt:
                    continue
                net = str(raw.get("network") or "world").strip().lower()
                evd = raw.get("event_date")
                evd_s = str(evd).strip() if evd and str(evd).lower() != "null" else ""
                ents = [str(e).strip().casefold() for e in (raw.get("entities") or []) if str(e).strip()]
                items.append(
                    {
                        "network": net,
                        "text": txt,
                        "entities": ents,
                        "event_date": evd_s,
                        "session_date": str(sess["session_date"]),
                    }
                )
        except Exception:
            pass
        return sess["session_key"], items, cost

    by_sk: dict[str, list[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_extract, s) for s in sessions]
        for fut in as_completed(futs):
            sk, items, cost = fut.result()
            by_sk[sk] = items
            total_usd += cost

    memories: list[dict[str, Any]] = []
    for s in sessions:
        memories.extend(by_sk.get(s["session_key"], []))

    rec = {
        "history_id": hid,
        "memories": memories,
        "write_usd": round(total_usd, 6),
        "write_s": round(perf_counter() - t0, 3),
    }
    HINDSIGHT_CACHE.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def main() -> None:
    cohort = load_stage3_cohort()
    evolved_fn = validate_and_compile(EVOLVED_POLICY_PATH.read_text(encoding="utf-8"))
    or_ledger, _ = open_campaign_ledgers()
    distill_client = MetaLLMClient(
        provider="openrouter",
        model="deepseek/deepseek-v4.1-flash-1017",
        ledger=or_ledger,
        run_id="stage3-build-distillers",
        run_cap_usd=8.0,
    )

    # 1. Run Sleep-Time LLM extraction for GluoMem v6 Dual-Loop, Mastra OM, and Hindsight 4-Net
    print(f"[Stage-3 Build] Running LLM memory writers on {len(cohort)} histories...", flush=True)
    gluo_distilled: dict[str, dict[str, Any]] = {}
    mastra_recs: dict[str, dict[str, Any]] = {}
    hindsight_recs: dict[str, dict[str, Any]] = {}

    for idx, h in enumerate(cohort, 1):
        hid = h["history_id"]
        # GluoMem v6 honors cryptographic retraction: withdrawn turns are physically purged!
        active_units = [u for u in h["units"] if not u.get("withdrawn")]
        # Reuse existing conv-44/conv-47 DeepSeek distilled cache if present!
        gluo_distilled[hid] = distill_history(
            history_id=hid,
            units=active_units,
            prompt=SEED_DISTILLER_PROMPT,
            client=distill_client,
            cache_dir=DISTILL_CACHE,
            max_workers=8,
        )
        mastra_recs[hid] = _run_mastra_om_history(h, distill_client)
        hindsight_recs[hid] = _run_hindsight_4net_history(h, distill_client)
        if idx % 5 == 0 or idx == len(cohort):
            print(f"  writers done {idx}/{len(cohort)}", flush=True)

    # 2. Encode with EmbeddingGemma2 (Dec 3 baseline) on local GPU ($0)
    print("[Stage-3 Build] Encoding with EmbeddingGemma2 (Dec 3 baseline)...", flush=True)
    gemma = SingleVectorBackend("gemma2", "google/embeddinggemma-2", revision=GEMMA_REVISION)
    gemma_p2k: dict[str, str] = {}
    gemma_p4k: dict[str, str] = {}
    gemma_lat: list[float] = []
    for h in cohort:
        units = [u for u in h["units"] if not u.get("withdrawn")]
        qs = h["questions"]
        raw_texts = [u["text"] for u in units]
        d_vecs, _ = gemma.encode(raw_texts, is_query=False)
        q_vecs, _ = gemma.encode([q["question"] for q in qs], is_query=True)
        bm25 = FastBM25(raw_texts)
        sizes = [u["size"] for u in units]
        skeys = [u["session_key"] for u in units]
        same = np.array(
            [skeys[i] is not None and skeys[i] == skeys[i + 1] for i in range(max(0, len(units) - 1))],
            dtype=bool,
        )
        for qi, q in enumerate(qs):
            t0 = perf_counter()
            lex = bm25.score(q["question"])
            if float(lex.max()) > 0:
                lex = lex / float(lex.max())
            sem = np.maximum(0.0, d_vecs @ q_vecs[qi])
            for budget, w, dest in ((2048, 0.90, gemma_p2k), (4096, 0.65, gemma_p4k)):
                sc = w * sem + (1.0 - w) * lex
                adj = sc.copy()
                if len(units) > 1:
                    adj[1:] += 0.40 * sc[:-1] * same
                    adj[:-1] += 0.40 * sc[1:] * same
                chosen: list[int] = []
                rem = budget
                for i_raw in np.argsort(-adj, kind="stable"):
                    i = int(i_raw)
                    if adj[i] <= 0:
                        break
                    if sizes[i] <= rem:
                        chosen.append(i)
                        rem -= sizes[i]
                dest[q["id"]] = _pack_lines([units[i]["text"] for i in sorted(chosen)], budget)
            gemma_lat.append((perf_counter() - t0) * 1000.0)
    gemma.unload()

    # 3. Encode with Native TopKMultiVectorBackend (topk-embed-v1-small, int8 quantized d=256) on GPU ($0)
    print("[Stage-3 Build] Encoding with native topk-embed-v1-small (int8 MaxSim)...", flush=True)
    topk = TopKMultiVectorBackend("topk_small", "topk-io/topk-embed-v1-small", max_dim=256)

    cpu_p2k, cpu_p4k, cpu_lat = {}, {}, []
    l2_p2k, l2_p4k, l2_lat = {}, {}, []
    dual_p2k, dual_p4k, dual_lat = {}, {}, []
    mastra_p2k, mastra_p4k, mastra_lat = {}, {}, []
    hs_p2k, hs_p4k, hs_lat = {}, {}, []

    for h in cohort:
        hid = h["history_id"]
        units = [u for u in h["units"] if not u.get("withdrawn")]
        qs = h["questions"]
        raw_texts = [u["text"] for u in units]
        dated_texts = [u["dated_text"] for u in units]
        sizes = np.array([u["size"] for u in units], dtype=np.int32)
        skeys = [u["session_key"] for u in units]
        is_user = np.array([bool(u.get("is_user")) for u in units], dtype=bool)
        uents = [u["entities"] for u in units]

        bm25_raw = FastBM25(raw_texts)
        bm25_dated = FastBM25(dated_texts)
        char4 = CharNGramBM25(dated_texts)

        # Encode L2 turns (int8 quantized MaxSim — production parity!)
        d_mats, _ = topk.encode(raw_texts, is_query=False)
        q_mats, _ = topk.encode([q["question"] for q in qs], is_query=True)
        dq, ds = quantize_int8(d_mats, 256)
        d_pad, d_mask = dequantize_padded(dq, ds, 256)
        l2_sem_raw, _ = maxsim_matrix_cuda(q_mats, d_pad, d_mask, 256)

        # Encode GluoMem Dual-Loop L1 distilled observations (int8 quantized MaxSim)
        obs_list = gluo_distilled[hid]["observations"]
        obs_lines = [format_obs_line(o, compact=True) for o in obs_list]
        if obs_lines:
            omats, _ = topk.encode(obs_lines, is_query=False)
            oq, os_s = quantize_int8(omats, 256)
            opad, omask = dequantize_padded(oq, os_s, 256)
            obs_sem_raw, _ = maxsim_matrix_cuda(q_mats, opad, omask, 256)
            obs_bm25 = FastBM25(obs_lines)
        else:
            obs_sem_raw = np.zeros((len(qs), 0), dtype=np.float32)
            obs_bm25 = None

        # Encode Hindsight 4-Net memories (mean-pool cosine + BM25 + entity + temporal RRF)
        hs_mems = hindsight_recs[hid]["memories"]
        hs_lines = [
            f"[{m['network'].upper()}{' ' + m['event_date'] if m['event_date'] else ''}] {m['text']}"
            for m in hs_mems
        ]
        if hs_lines:
            hmats, _ = topk.encode(hs_lines, is_query=False)
            _, _, h_means = slice_and_norm(hmats, 256)
            _, _, q_means = slice_and_norm(q_mats, 256)
            hs_sem_mat = np.maximum(0.0, q_means @ h_means.T)
            hs_bm25 = FastBM25(hs_lines)
        else:
            hs_sem_mat = np.zeros((len(qs), 0), dtype=np.float32)
            hs_bm25 = None

        # Mastra OM rolling reflected log (chronological, plus query-relevant ranking if > budget)
        m_log = mastra_recs[hid]["reflected_log"] or mastra_recs[hid]["observations"]
        m_bm25 = FastBM25(m_log) if m_log else None
        if m_log:
            mmats, _ = topk.encode(m_log, is_query=False)
            _, _, m_means = slice_and_norm(mmats, 256)
            _, _, q_means_m = slice_and_norm(q_mats, 256)
            m_sem_mat = np.maximum(0.0, q_means_m @ m_means.T)
        else:
            m_sem_mat = np.zeros((len(qs), 0), dtype=np.float32)

        prof_lines = gluo_distilled[hid].get("profile_updates") or []
        prof_bm25 = FastBM25(prof_lines) if prof_lines else None

        for qi, q in enumerate(qs):
            qid = q["id"]
            intent = q["intent"]
            lex = bm25_raw.score(q["question"])
            if float(lex.max()) > 0:
                lex = lex / float(lex.max())
            lex_d = bm25_dated.score(q["question"])
            if float(lex_d.max()) > 0:
                lex_d = lex_d / float(lex_d.max())
            c4 = char4.score(q["question"])
            if float(c4.max()) > 0:
                c4 = c4 / float(c4.max())
            sem_l2 = norm_maxsim_row(l2_sem_raw[qi])
            zero_sem = np.zeros_like(sem_l2)

            # A1: GluoMem Tier 1 CPU BM25 + Date Anchoring
            t0 = perf_counter()
            for budget, dest in ((2048, cpu_p2k), (4096, cpu_p4k)):
                idxs = evolved_fn(
                    h["family"], intent, lex, lex_d, c4, zero_sem, sizes, uents, skeys, is_user, budget
                )
                dest[qid] = _render_turns(units, idxs, budget)
            cpu_lat.append((perf_counter() - t0) * 1000.0)

            # A3: GluoMem Tier 3 TopK Int8 MaxSim L2 Evolved ($0 write LLM)
            t0 = perf_counter()
            for budget, dest in ((2048, l2_p2k), (4096, l2_p4k)):
                idxs = evolved_fn(
                    h["family"], intent, lex, lex_d, c4, sem_l2, sizes, uents, skeys, is_user, budget
                )
                dest[qid] = _render_turns(units, idxs, budget)
            l2_lat.append((perf_counter() - t0) * 1000.0)

            # A4: GluoMem v6 Dual-Loop (L0 Profile + L1 Sleep-Time + Corroborating L2 Int8 MaxSim)
            t0 = perf_counter()
            for budget, dest in ((2048, dual_p2k), (4096, dual_p4k)):
                # L0 compact profile (<= 10% of budget)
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
                # L1 observations (45% of remaining)
                o_picked: list[str] = []
                o_bytes = 0
                if obs_lines and obs_bm25 is not None:
                    o_lim = int(round((budget - p_bytes) * 0.45))
                    o_sem = norm_maxsim_row(obs_sem_raw[qi])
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
                # L2 verbatim corroborating drilldown (remaining budget)
                phdr = "=== PROFILE ===\n" if p_picked else ""
                ohdr = "=== OBSERVATIONS ===\n" if o_picked else ""
                vhdr = "=== TRANSCRIPT ===\n"
                ovh = len(phdr.encode()) + len(ohdr.encode()) + len(vhdr.encode())
                rem = max(0, budget - p_bytes - o_bytes - ovh)
                v_txt = ""
                if rem >= 120:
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
            dual_lat.append((perf_counter() - t0) * 1000.0)

            # B2: Mastra Observational Memory (reflected observation log packed within budget)
            t0 = perf_counter()
            for budget, dest in ((2048, mastra_p2k), (4096, mastra_p4k)):
                if not m_log:
                    dest[qid] = ""
                    continue
                total_m_bytes = sum(len(x.encode("utf-8")) + 1 for x in m_log)
                if total_m_bytes <= budget:
                    dest[qid] = _pack_lines(m_log, budget)
                else:
                    # Mastra log fits chronologically up to budget; if larger than budget, rank top obs
                    ml = m_bm25.score(q["question"]) if m_bm25 is not None else np.zeros(len(m_log))
                    if float(ml.max()) > 0:
                        ml = ml / float(ml.max())
                    msc = 0.70 * m_sem_mat[qi] + 0.30 * ml
                    chosen_m: list[int] = []
                    used_m = 0
                    for mi in np.argsort(-msc, kind="stable"):
                        ii = int(mi)
                        b = len(m_log[ii].encode("utf-8")) + 1
                        if used_m + b <= budget:
                            chosen_m.append(ii)
                            used_m += b
                    chosen_m.sort()
                    dest[qid] = _pack_lines([m_log[ii] for ii in chosen_m], budget)
            mastra_lat.append((perf_counter() - t0) * 1000.0)

            # B3: Hindsight 4-Network (4-way semantic + BM25 + entity + temporal RRF fusion)
            t0 = perf_counter()
            q_ents = extract_entities(q["question"])
            for budget, dest in ((2048, hs_p2k), (4096, hs_p4k)):
                if not hs_lines or hs_bm25 is None:
                    dest[qid] = ""
                    continue
                n_h = len(hs_lines)
                sem_h = hs_sem_mat[qi]
                lex_h = hs_bm25.score(q["question"])
                ent_h = np.array(
                    [
                        len(q_ents & set(m["entities"])) / max(1, len(q_ents)) if q_ents else 0.0
                        for m in hs_mems
                    ],
                    dtype=np.float64,
                )
                tmp_h = np.array(
                    [1.0 if (intent.is_temporal and m["event_date"]) else 0.0 for m in hs_mems],
                    dtype=np.float64,
                )
                # 4-way RRF (k=60)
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
            hs_lat.append((perf_counter() - t0) * 1000.0)

    topk.unload()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    systems = [
        ("gluomem_cpu_bm25", "A", 0.0, 0.0, cpu_lat, cpu_p2k, cpu_p4k),
        ("gluomem_gemma2_dec3", "A", 0.0, 0.0, gemma_lat, gemma_p2k, gemma_p4k),
        ("gluomem_topk_l2_evolved", "A", 0.0, 0.0, l2_lat, l2_p2k, l2_p4k),
        (
            "gluomem_dualloop_v6",
            "A",
            sum(r["total_cost_usd"] for r in gluo_distilled.values()),
            0.0,
            dual_lat,
            dual_p2k,
            dual_p4k,
        ),
        (
            "mastra_om",
            "B",
            sum(r["write_usd"] for r in mastra_recs.values()),
            sum(r["write_s"] for r in mastra_recs.values()),
            mastra_lat,
            mastra_p2k,
            mastra_p4k,
        ),
        (
            "hindsight_4net",
            "B",
            sum(r["write_usd"] for r in hindsight_recs.values()),
            sum(r["write_s"] for r in hindsight_recs.values()),
            hs_lat,
            hs_p2k,
            hs_p4k,
        ),
    ]
    for name, track, w_usd, w_s, lats, p2, p4 in systems:
        bundle = {
            "system": name,
            "track": track,
            "n_questions": len(p2),
            "write_usd": round(w_usd, 6),
            "write_s": round(w_s, 2),
            "search_p50_ms": round(float(np.percentile(lats, 50)), 3) if lats else 0.0,
            "search_p95_ms": round(float(np.percentile(lats, 95)), 3) if lats else 0.0,
            "packets": {"2048": p2, "4096": p4},
        }
        out_p = OUT_DIR / f"{name}.json"
        out_p.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[Saved {name}] track={track} Qs={len(p2)} write_usd=${w_usd:.4f} "
            f"p50={bundle['search_p50_ms']}ms p95={bundle['search_p95_ms']}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
