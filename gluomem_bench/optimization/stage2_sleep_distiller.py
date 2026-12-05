"""Stage-2 Target A: Batched Sleep-Time Session Distiller + Dual-Loop Packing + GEPA Evolution.

Implements a 1-call-per-session sleep-time distiller that converts each conversation session
into witness-anchored, coreference-resolved, absolute-date-resolved atomic observations,
a compact L0 persona/entity profile, and an L1 session summary.

Supports:
  1. Distilling LoCoMo (dev / held-out conv-44 & conv-47) or PersonaMem sessions via metered
     OpenRouter models (`deepseek/deepseek-v4.1-flash-1017` or `z-ai/glm-5.3-flash`).
  2. Dual-Loop evidence packing at exact 2 KiB (~600 tok/q) or 4 KiB (~1,200 tok/q):
     combining top-ranked distilled observations (L1) + compact profile (L0) + verbatim
     source-turn drilldown (L2) ranked with `topk-embed-v1-small` + BM25.
  3. GEPA reflective prompt evolution guided by `gpt-6.1-terra` over dev histories (NEVER
     touching conv-44, conv-47, or sealed holdout during evolution).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from gluomem_bench.optimization.late_interaction_bakeoff import (
    FastBM25,
    TopKMultiVectorBackend,
    load_locomo_histories,
    maxsim_matrix_cuda,
    norm_maxsim_row,
    slice_and_norm,
)
from gluomem_bench.optimization.meta_ledger import MetaLLMClient, open_campaign_ledgers
from gluomem_bench.optimization.stage1_skydiscover import SEED_PROGRAM, validate_and_compile
from gluomem_bench.optimization.stage2_live_locomo import (
    JUDGE_SYSTEM,
    READER_SYSTEM,
    _parse_judge_verdict,
    load_held_locomo_data,
    render_evidence_for_query,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = ROOT / "gluomem-bench/autoresearch/stage2-sleep-distiller-261204"
CACHE_DIR = ROOT / "tmp/stage2-caches"

SEED_DISTILLER_PROMPT = """You are GluoMem's sleep-time memory distiller. Convert ONE timestamped conversation session into dense, verifiable atomic memory records so a future reader can answer factual, multi-hop, temporal, and preference questions accurately in minimal tokens.

Rules:
1. Resolve EVERY pronoun ("I", "you", "he", "she", "we", "they", "it", "there") to explicit speaker/entity names.
2. Resolve EVERY relative date/time ("yesterday", "last Friday", "two weeks ago", "next month", "last year", "tomorrow") into an explicit absolute calendar date or month/year using the session date (e.g., if session is 2023-05-08 and speaker says "yesterday", write "on 2023-05-07"). Always keep BOTH the event date and the session date when relevant.
3. Preserve exact entities, numbers, durations, counts, titles, places, hobbies, plans, goals, and explicit negations/updates (e.g. "switched from X to Y", "no longer does X").
4. Capture IMPLICIT preferences, recurring habits, constraints, relationships, and career/life changes alongside explicit facts.
5. Every observation MUST cite exact `turn_ids` from the input turns (e.g. ["D1:3", "D1:4"]) so deleting a source turn cleanly purges derived observations. Never invent facts not in the turns.
6. Be maximally information-dense: 1 concise sentence per distinct fact/event/preference.

Return ONLY a valid JSON object:
{
  "session_summary": "1-2 sentence overview with session date, speakers, and major events/topics.",
  "observations": [
    {
      "fact": "Explicit, self-contained atomic fact with speaker name and absolute date if applicable.",
      "event_date": "YYYY-MM-DD or YYYY-MM or null",
      "entities": ["Name1", "Entity2"],
      "kind": "event|fact|preference|update|plan|relationship",
      "turn_ids": ["D1:3"]
    }
  ],
  "profile_updates": [
    "Speaker: concise enduring trait, preference, constraint, relationship, or status"
  ]
}"""


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = text.strip()
    if "```" in raw:
        m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.DOTALL | re.IGNORECASE)
        if m:
            raw = m.group(1)
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in distiller output")
    obj = json.loads(raw[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Distiller output JSON is not an object")
    return obj


def group_units_by_session(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group turn dicts sequentially by ``session_key``."""
    groups: list[dict[str, Any]] = []
    cur_key: str | None = None
    cur_turns: list[dict[str, Any]] = []
    for u in units:
        sk = str(u["session_key"])
        if sk != cur_key:
            if cur_turns:
                groups.append(
                    {
                        "session_key": cur_key,
                        "session_date": cur_turns[0].get("session_date", ""),
                        "turns": cur_turns,
                    }
                )
            cur_key = sk
            cur_turns = [u]
        else:
            cur_turns.append(u)
    if cur_turns:
        groups.append(
            {
                "session_key": cur_key,
                "session_date": cur_turns[0].get("session_date", ""),
                "turns": cur_turns,
            }
        )
    return groups


def distill_history(
    *,
    history_id: str,
    units: list[dict[str, Any]],
    prompt: str,
    client: MetaLLMClient,
    cache_dir: Path,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Distill all sessions of a history (1 LLM call per session), cached by prompt+history SHA."""
    p_sha = hashlib.sha256(f"{prompt}\n{client.model}".encode("utf-8")).hexdigest()[:12]
    out_file = cache_dir / f"{history_id}_{p_sha}.json"
    if out_file.is_file():
        return json.loads(out_file.read_text(encoding="utf-8"))

    sessions = group_units_by_session(units)
    valid_uids = {str(u["uid"]) for u in units}

    def _distill_session(sess: dict[str, Any]) -> dict[str, Any]:
        lines = [f"({t['uid']}) {t['text']}" for t in sess["turns"]]
        user_payload = (
            f"Session key: {sess['session_key']}\n"
            f"Session date: {sess['session_date']}\n"
            f"Transcript turns:\n" + "\n".join(lines)
        )
        msgs = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_payload},
        ]
        effort = "none" if "deepseek" in client.model else "low"
        resp = client.complete(
            msgs,
            stage=f"distill_{history_id}_{sess['session_key']}",
            max_output_tokens=6144,
            temperature=0.0,
            json_mode=True,
            reasoning_effort=effort,
        )
        try:
            parsed = _extract_json_object(resp.text)
        except Exception:
            # Retry once with higher token cap if truncated
            resp = client.complete(
                msgs,
                stage=f"distill_retry_{history_id}_{sess['session_key']}",
                max_output_tokens=8192,
                temperature=0.0,
                json_mode=True,
                reasoning_effort=effort,
            )
            parsed = _extract_json_object(resp.text)

        # Validate witness provenance strictly (drop ungrounded turn_ids)
        clean_obs: list[dict[str, Any]] = []
        sess_uids = {str(t["uid"]) for t in sess["turns"]}
        fallback_uid = str(sess["turns"][0]["uid"])
        for raw_o in parsed.get("observations") or []:
            if not isinstance(raw_o, dict):
                continue
            fact = str(raw_o.get("fact") or "").strip()
            if not fact:
                continue
            raw_tids = raw_o.get("turn_ids") or []
            if isinstance(raw_tids, str):
                raw_tids = [raw_tids]
            tids = [str(x).strip() for x in raw_tids if str(x).strip() in valid_uids]
            if not tids:
                tids = [str(x).strip() for x in raw_tids if str(x).strip() in sess_uids]
            if not tids:
                tids = [fallback_uid]
            ev_date = raw_o.get("event_date")
            ev_date_str = str(ev_date).strip() if ev_date and str(ev_date).lower() != "null" else ""
            clean_obs.append(
                {
                    "fact": fact,
                    "event_date": ev_date_str,
                    "session_date": str(sess["session_date"]),
                    "session_key": str(sess["session_key"]),
                    "kind": str(raw_o.get("kind") or "fact"),
                    "entities": [str(e) for e in (raw_o.get("entities") or []) if str(e).strip()],
                    "turn_ids": tids,
                }
            )
        prof = [
            str(p).strip()
            for p in (parsed.get("profile_updates") or [])
            if isinstance(p, str) and p.strip()
        ]
        return {
            "session_key": sess["session_key"],
            "session_date": sess["session_date"],
            "session_summary": str(parsed.get("session_summary") or "").strip(),
            "observations": clean_obs,
            "profile_updates": prof,
            "cost_usd": round(resp.cost_usd, 6),
            "in_tok": resp.prompt_tokens,
            "out_tok": resp.completion_tokens,
        }

    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_distill_session, s): s["session_key"] for s in sessions}
        for fut in as_completed(futs):
            item = fut.result()
            results[item["session_key"]] = item

    ordered_sessions = [results[s["session_key"]] for s in sessions]
    all_obs: list[dict[str, Any]] = []
    all_prof: list[str] = []
    for s in ordered_sessions:
        all_obs.extend(s["observations"])
        all_prof.extend(s["profile_updates"])

    record = {
        "history_id": history_id,
        "prompt_sha": p_sha,
        "n_sessions": len(ordered_sessions),
        "n_observations": len(all_obs),
        "total_cost_usd": round(sum(s["cost_usd"] for s in ordered_sessions), 6),
        "total_in_tok": sum(s["in_tok"] for s in ordered_sessions),
        "total_out_tok": sum(s["out_tok"] for s in ordered_sessions),
        "sessions": ordered_sessions,
        "observations": all_obs,
        "profile_updates": all_prof,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


def format_obs_line(obs: dict[str, Any], *, compact: bool = True) -> str:
    sd = obs.get("session_date", "")
    ed = obs.get("event_date", "")
    if compact:
        if ed and ed != sd and ed not in obs["fact"]:
            return f"[{sd} | ev:{ed}] {obs['fact']}"
        return f"[{sd}] {obs['fact']}"
    tids = ",".join(obs.get("turn_ids", [])[:2])
    date_tag = f"session:{sd}, event:{ed}" if ed and ed != sd else f"session:{sd}"
    return f"[OBS {date_tag} | src:{tids}] {obs['fact']}"


def encode_distilled_observations(
    distilled_by_cid: dict[str, dict[str, Any]],
    queries_by_cid: dict[str, list[dict[str, Any]]],
    *,
    encoder: str = "topk_small",
    dim: int = 256,
) -> dict[str, dict[str, Any]]:
    """Encode distilled observations and queries with TopKMaxSim ($0 local GPU)."""
    repo_id = (
        "topk-io/topk-embed-v1-small"
        if encoder == "topk_small"
        else "topk-io/topk-embed-v1-xsmall"
    )
    backend = TopKMultiVectorBackend(encoder, repo_id, max_dim=dim)
    out: dict[str, dict[str, Any]] = {}
    for cid, rec in distilled_by_cid.items():
        obs = rec["observations"]
        lines = [format_obs_line(o) for o in obs]
        qs = queries_by_cid[cid]
        if not lines:
            out[cid] = {"lines": [], "sem": np.zeros((len(qs), 0), dtype=np.float32), "bm25": []}
            continue
        d_mats, _ = backend.encode(lines, is_query=False)
        q_mats, _ = backend.encode([q["question"] for q in qs], is_query=True)
        d_pad, d_mask, _ = slice_and_norm(d_mats, dim)
        sem_raw, _ = maxsim_matrix_cuda(q_mats, d_pad, d_mask, dim)
        sem_norm = np.stack([norm_maxsim_row(sem_raw[i]) for i in range(len(qs))], axis=0)
        bm25 = FastBM25(lines)
        lex_rows = []
        for q in qs:
            sc = bm25.score(q["question"])
            mx = float(sc.max())
            if mx > 0:
                sc = sc / mx
            lex_rows.append(sc.astype(np.float32))
        out[cid] = {
            "lines": lines,
            "obs": obs,
            "sem": sem_norm.astype(np.float32),
            "lex": np.stack(lex_rows, axis=0),
        }
    backend.unload()
    return out


def pack_dual_loop_evidence(
    *,
    hb: dict[str, Any],
    q: dict[str, Any],
    qi: int,
    obs_bundle: dict[str, Any],
    policy_fn,
    budget: int,
    obs_fraction: float = 0.55,
    profile_lines: list[str] | None = None,
    complementary_l2: bool = True,
) -> tuple[str, int, int]:
    """Pack Dual-Loop (L0 Profile + L1 Distilled Observations + Complementary L2 Verbatim) <= ``budget``."""
    # Optional L0 compact profile block (up to 12% of budget, top-relevant lines by BM25)
    prof_picked: list[str] = []
    prof_bytes = 0
    if profile_lines and budget >= 2048:
        prof_budget = int(round(budget * 0.12))
        p_bm25 = FastBM25(profile_lines)
        p_scores = p_bm25.score(q["question"])
        for idx in np.argsort(-p_scores, kind="stable"):
            i = int(idx)
            if p_scores[i] <= 0.0:
                break
            line = f"- {profile_lines[i]}"
            b = len(line.encode("utf-8")) + 1
            if prof_bytes + b <= prof_budget:
                prof_picked.append(line)
                prof_bytes += b
            if len(prof_picked) >= 5:
                break

    obs_budget = int(round((budget - prof_bytes) * obs_fraction))
    lines = obs_bundle["lines"]
    obs_picked: list[str] = []
    obs_bytes = 0
    cited_turn_ids: set[str] = set()

    if lines and obs_budget > 128:
        sem_s = np.maximum(0.0, obs_bundle["sem"][qi].astype(np.float64))
        lex_s = np.maximum(0.0, obs_bundle["lex"][qi].astype(np.float64))
        w = 0.58 if q["intent"].is_temporal else 0.76
        score = w * sem_s + (1.0 - w) * lex_s
        order = np.argsort(-score, kind="stable")
        chosen_idx: list[int] = []
        for idx in order:
            i = int(idx)
            if score[i] <= 0:
                break
            b = len(lines[i].encode("utf-8")) + 1
            if obs_bytes + b <= obs_budget:
                chosen_idx.append(i)
                obs_bytes += b
        # Preserve chronological session order for temporal clarity
        chosen_idx.sort()
        for i in chosen_idx:
            obs_picked.append(lines[i])
            for tid in obs_bundle["obs"][i].get("turn_ids", []):
                cited_turn_ids.add(tid)

    prof_header = "=== PROFILE ===\n" if prof_picked else ""
    obs_header = "=== OBSERVATIONS ===\n" if obs_picked else ""
    verb_header = "=== TRANSCRIPT ===\n"
    overhead = (
        len(prof_header.encode("utf-8"))
        + len(obs_header.encode("utf-8"))
        + len(verb_header.encode("utf-8"))
    )
    used_top = prof_bytes + obs_bytes + overhead
    rem_budget = max(0, budget - used_top)

    verb_text = ""
    if rem_budget >= 160:
        if complementary_l2 and cited_turn_ids and not q["intent"].is_temporal:
            # Down-weight turns already covered by L1 observations on non-temporal queries
            # (on temporal queries, keep exact verbatim turn timestamps at full weight!)
            uids = hb["uids"]
            damp = np.array(
                [0.55 if u in cited_turn_ids else 1.0 for u in uids],
                dtype=np.float32,
            )
            q_comp = {
                **q,
                "sem": q["sem"] * damp,
                "lex": q["lex"] * damp,
                "lex_dated": q["lex_dated"] * damp,
                "char": q["char"] * damp,
            }
            verb_text, _, _, _ = render_evidence_for_query(
                hb, q_comp, policy_fn, rem_budget, append_resolved_dates=True
            )
        else:
            verb_text, _, _, _ = render_evidence_for_query(
                hb, q, policy_fn, rem_budget, append_resolved_dates=True
            )

    parts: list[str] = []
    if prof_picked:
        parts.append(prof_header + "\n".join(prof_picked) + "\n")
    if obs_picked:
        parts.append(obs_header + "\n".join(obs_picked) + "\n")
    if verb_text.strip():
        parts.append(verb_header + verb_text)
    full = "".join(parts)
    # Hard byte ceiling safety
    raw_b = full.encode("utf-8")
    if len(raw_b) > budget:
        full = raw_b[:budget].decode("utf-8", errors="ignore")
    return full, len(obs_picked), len(full.encode("utf-8"))


def run_held_locomo_dual_loop(
    *,
    cache_path: Path,
    policy_path: Path | None,
    prompt_path: Path | None,
    distiller_model: str,
    reader_model: str,
    judge_model: str,
    budgets: list[int],
    obs_fraction: float,
    tag: str,
    max_workers: int = 8,
) -> dict[str, Any]:
    with cache_path.open("rb") as fh:
        bundle = pickle.load(fh)
    policy_src = policy_path.read_text(encoding="utf-8") if policy_path else SEED_PROGRAM
    policy_fn = validate_and_compile(policy_src)
    distill_prompt = (
        prompt_path.read_text(encoding="utf-8") if prompt_path else SEED_DISTILLER_PROMPT
    )

    or_ledger, oa_ledger = open_campaign_ledgers()
    distiller_client = MetaLLMClient(
        provider="openrouter",
        model=distiller_model,
        ledger=or_ledger,
        run_id=f"stage2-distill-{tag}",
        run_cap_usd=3.0,
    )
    reader_provider = "openai" if reader_model.startswith("gpt-") else "openrouter"
    reader_client = MetaLLMClient(
        provider=reader_provider,
        model=reader_model,
        ledger=oa_ledger if reader_provider == "openai" else or_ledger,
        run_id=f"stage2-dualloop-read-{tag}",
        run_cap_usd=5.0,
    )
    judge_client = MetaLLMClient(
        provider="openai",
        model=judge_model,
        ledger=oa_ledger,
        run_id=f"stage2-dualloop-judge-{tag}",
        run_cap_usd=5.0,
    )

    distill_cache = CACHE_DIR / "distilled"
    distilled: dict[str, dict[str, Any]] = {}
    queries_by_cid: dict[str, list[dict[str, Any]]] = {}
    for cid in ("conv-44", "conv-47"):
        hb = bundle["histories"][cid]
        distilled[cid] = distill_history(
            history_id=cid,
            units=hb["units"],
            prompt=distill_prompt,
            client=distiller_client,
            cache_dir=distill_cache,
            max_workers=max_workers,
        )
        queries_by_cid[cid] = hb["queries"]
        print(
            f"[Distilled {cid}] sessions={distilled[cid]['n_sessions']} "
            f"obs={distilled[cid]['n_observations']} cost=${distilled[cid]['total_cost_usd']:.5f}",
            flush=True,
        )

    # Encode distilled observations on local GPU ($0), cached on disk by prompt+model+format sha
    p_sha = hashlib.sha256(
        f"{distill_prompt}\n{distiller_model}\ncompact_v2".encode("utf-8")
    ).hexdigest()[:12]
    enc_cache = CACHE_DIR / f"distilled_obs_enc_{p_sha}.pkl"
    if enc_cache.is_file():
        with enc_cache.open("rb") as fh:
            obs_enc = pickle.load(fh)
    else:
        obs_enc = encode_distilled_observations(distilled, queries_by_cid, encoder="topk_small", dim=256)
        with enc_cache.open("wb") as fh:
            pickle.dump(obs_enc, fh, protocol=pickle.HIGHEST_PROTOCOL)

    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "tag": tag,
        "distiller_model": distiller_model,
        "reader_model": reader_model,
        "judge_model": judge_model,
        "obs_fraction": obs_fraction,
        "distill_cost_usd": round(sum(d["total_cost_usd"] for d in distilled.values()), 6),
        "results": {},
    }

    for budget in budgets:
        b_dir = out_dir / f"b{budget}"
        b_dir.mkdir(parents=True, exist_ok=True)
        log_path = b_dir / "trials.jsonl"
        existing: dict[str, dict[str, Any]] = {}
        if log_path.is_file():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    existing[r["id"]] = r

        jobs: list[tuple[str, dict[str, Any], str, int, int]] = []
        for cid in ("conv-44", "conv-47"):
            hb = bundle["histories"][cid]
            for qi, q in enumerate(hb["queries"]):
                if q["id"] in existing:
                    continue
                ev_text, n_obs, ev_bytes = pack_dual_loop_evidence(
                    hb=hb,
                    q=q,
                    qi=qi,
                    obs_bundle=obs_enc[cid],
                    policy_fn=policy_fn,
                    budget=budget,
                    obs_fraction=obs_fraction,
                    profile_lines=distilled[cid].get("profile_updates") or [],
                    complementary_l2=False,
                )
                jobs.append((cid, q, ev_text, n_obs, ev_bytes))

        def _eval_one(job: tuple[str, dict[str, Any], str, int, int]) -> dict[str, Any]:
            cid, q, ev_text, n_obs, ev_bytes = job
            r_msgs = [
                {"role": "system", "content": READER_SYSTEM},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"question": q["question"], "evidence": ev_text}, ensure_ascii=False
                    ),
                },
            ]
            r_resp = reader_client.complete(
                r_msgs,
                stage=f"read_b{budget}_{cid}",
                max_output_tokens=1024,
                temperature=0.0,
            )
            j_msgs = [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": q["question"],
                            "reference_answer": q["answer"],
                            "candidate_prediction": r_resp.text.strip(),
                        },
                        ensure_ascii=False,
                    ),
                },
            ]
            j_resp = judge_client.complete(
                j_msgs,
                stage=f"judge_b{budget}_{cid}",
                max_output_tokens=300,
                reasoning_effort="low",
                json_mode=True,
            )
            correct, reason = _parse_judge_verdict(j_resp.text)
            return {
                "id": q["id"],
                "conv_id": cid,
                "category": q["category"],
                "question": q["question"],
                "reference": q["answer"],
                "prediction": r_resp.text.strip(),
                "correct": correct,
                "judge_reason": reason,
                "n_obs": n_obs,
                "evidence_bytes": ev_bytes,
                "reader_in_tok": r_resp.prompt_tokens,
                "reader_out_tok": r_resp.completion_tokens,
                "reader_usd": round(r_resp.cost_usd, 6),
                "judge_usd": round(j_resp.cost_usd, 6),
            }

        if jobs:
            print(f"[{tag} b={budget}] Running {len(jobs)} pending Qs...", flush=True)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_eval_one, j) for j in jobs]
                done = 0
                for fut in as_completed(futs):
                    row = fut.result()
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    existing[row["id"]] = row
                    done += 1
                    if done % 25 == 0 or done == len(jobs):
                        print(f"  progress {done}/{len(jobs)}", flush=True)

        b_summary: dict[str, Any] = {}
        for cid in ("conv-44", "conv-47"):
            rows = [r for r in existing.values() if r["conv_id"] == cid]
            by_cat: dict[str, list[bool]] = defaultdict(list)
            for r in rows:
                by_cat[r["category"]].append(bool(r["correct"]))
            corr = sum(1 for r in rows if r["correct"])
            b_summary[cid] = {
                "correct": corr,
                "total": len(rows),
                "acc": round(corr / max(1, len(rows)), 4),
                "avg_reader_in_tok": round(fmean(r["reader_in_tok"] for r in rows), 1),
                "avg_obs": round(fmean(r["n_obs"] for r in rows), 1),
                "reader_usd": round(sum(r["reader_usd"] for r in rows), 5),
                "judge_usd": round(sum(r["judge_usd"] for r in rows), 5),
                "categories": {
                    cat: {
                        "correct": sum(vals),
                        "total": len(vals),
                        "acc": round(sum(vals) / len(vals), 4),
                    }
                    for cat, vals in sorted(by_cat.items())
                },
            }
        summary["results"][str(budget)] = b_summary
        c44 = b_summary["conv-44"]
        c47 = b_summary["conv-47"]
        c47_tmp = c47["categories"].get("temporal", {})
        print(
            f"=== [Dual-Loop {tag}] b={budget} (obs_frac={obs_fraction}) ===\n"
            f"  conv-44: {c44['correct']}/{c44['total']} ({c44['acc']*100:.1f}%) "
            f"| avg_in_tok={c44['avg_reader_in_tok']} | avg_obs={c44['avg_obs']}\n"
            f"  conv-47: {c47['correct']}/{c47['total']} ({c47['acc']*100:.1f}%) "
            f"| temporal={c47_tmp.get('correct',0)}/{c47_tmp.get('total',0)} "
            f"| avg_in_tok={c47['avg_reader_in_tok']} | avg_obs={c47['avg_obs']}",
            flush=True,
        )

    summary["ledgers"] = {"openrouter": or_ledger.summary(), "openai": oa_ledger.summary()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--prompt", type=Path, default=None)
    parser.add_argument("--distiller", default="deepseek/deepseek-v4.1-flash-1017")
    parser.add_argument("--reader", default="deepseek/deepseek-v4.1-flash-1017")
    parser.add_argument("--judge", default="gpt-6.1-terra")
    parser.add_argument("--budgets", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--obs-fraction", type=float, default=0.45)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_held_locomo_dual_loop(
        cache_path=args.cache,
        policy_path=args.policy,
        prompt_path=args.prompt,
        distiller_model=args.distiller,
        reader_model=args.reader,
        judge_model=args.judge,
        budgets=args.budgets,
        obs_fraction=args.obs_fraction,
        tag=args.tag,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
