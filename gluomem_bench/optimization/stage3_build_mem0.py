"""Stage-3 Track B Competitor Builder: Real unmodified ``mem0ai==2.2.1`` OSS library.

Ingests all 37 Stage-3 Sealed Holdout histories (302 unseen Qs) into isolated local Qdrant
Mem0 stores using Mem0's native configuration (OpenRouter ``deepseek/deepseek-v4.1-flash-1017``
extractor + OpenAI ``text-embedding-3-small`` embeddings), records exact write wall time,
search p50/p95 ms, and packs top-K Mem0 memories strictly within 2048 B and 4096 B budgets.

Saves resumable per-history checkpoints to ``tmp/stage3-packets/mem0_histories/`` and
consolidated packet bundle to ``tmp/stage3-packets/mem0_2_2_1.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from gluomem_bench.optimization.meta_ledger import load_api_key
from gluomem_bench.optimization.stage3_cohort import load_stage3_cohort

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "tmp/stage3-packets"
HIST_DIR = OUT_DIR / "mem0_histories"
OUT_PATH = OUT_DIR / "mem0_2_2_1.json"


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


def _group_sessions(units: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    cur_k: str | None = None
    cur: list[dict[str, Any]] = []
    for u in units:
        sk = str(u["session_key"])
        if sk != cur_k:
            if cur:
                groups.append(cur)
            cur_k = sk
            cur = [u]
        else:
            cur.append(u)
    if cur:
        groups.append(cur)
    return groups


def _process_history(
    hist: dict[str, Any],
    *,
    openrouter_key: str,
    openai_key: str,
) -> dict[str, Any]:
    hid = hist["history_id"]
    ckpt = HIST_DIR / f"{hid}.json"
    if ckpt.is_file():
        return json.loads(ckpt.read_text(encoding="utf-8"))

    from mem0 import Memory

    # Note: Mem0 2.2.1 has no cryptographic source-offset retraction; ingest active+withdrawn turns
    # identically to how real users stream transcripts into Mem0 (no cheating).
    sessions = _group_sessions(hist["units"])
    # Group session turns into ~6,500-char chunks (matching GluoMem/Mastra/Hindsight session chunks)
    batches: list[list[dict[str, str]]] = []
    for sess in sessions:
        cur_msgs: list[dict[str, str]] = []
        cur_chars = 0
        for u in sess:
            role = "user" if u.get("is_user", True) else "assistant"
            txt = str(u["text"])[:1200]
            if cur_msgs and cur_chars + len(txt) > 6500:
                batches.append(cur_msgs)
                cur_msgs = []
                cur_chars = 0
            cur_msgs.append({"role": role, "content": txt})
            cur_chars += len(txt)
        if cur_msgs:
            batches.append(cur_msgs)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        cfg = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "openai_base_url": "https://openrouter.ai/api/v1",
                    "api_key": openrouter_key,
                    "temperature": 0.0,
                    "max_tokens": 4096,
                },
            },
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": "text-embedding-3-small",
                    "api_key": openai_key,
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "path": td,
                    "on_disk": False,
                    "embedding_model_dims": 1536,
                },
            },
            "history_db_path": str(Path(td) / "hist.db"),
        }
        mem = Memory.from_config(cfg)
        t_write0 = perf_counter()
        n_added = 0
        write_errors = 0
        for batch in batches:
            try:
                res = mem.add(batch, user_id=hid)
                if isinstance(res, dict):
                    n_added += len(res.get("results") or [])
            except Exception:
                write_errors += 1
        write_s = perf_counter() - t_write0

        # Query every question in this history
        packets_2k: dict[str, str] = {}
        packets_4k: dict[str, str] = {}
        lat_ms: list[float] = []
        for q in hist["questions"]:
            t0 = perf_counter()
            try:
                sr = mem.search(q["question"], filters={"user_id": hid}, limit=30)
                items = sr.get("results", []) if isinstance(sr, dict) else (sr or [])
            except Exception:
                items = []
            lat_ms.append((perf_counter() - t0) * 1000.0)
            mem_lines = [
                f"- {it.get('memory', '')}"
                for it in items
                if isinstance(it, dict) and str(it.get("memory", "")).strip()
            ]
            packets_2k[q["id"]] = _pack_lines(mem_lines, 2048)
            packets_4k[q["id"]] = _pack_lines(mem_lines, 4096)
        try:
            mem.vector_store.client.close()
        except Exception:
            pass
        try:
            mem.db.connection.close()
        except Exception:
            pass

    rec = {
        "history_id": hid,
        "family": hist["family"],
        "n_batches": len(batches),
        "n_memories_added": n_added,
        "write_errors": write_errors,
        "write_s": round(write_s, 3),
        "search_lat_ms": [round(x, 2) for x in lat_ms],
        "packets_2048": packets_2k,
        "packets_4096": packets_4k,
    }
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    os.environ["MEM0_TELEMETRY"] = "False"
    openrouter_key = load_api_key("OPENROUTER_API_KEY")
    openai_key = load_api_key("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = openai_key
    os.environ["OPENROUTER_API_KEY"] = openrouter_key

    cohort = load_stage3_cohort()
    if args.limit > 0:
        cohort = cohort[: args.limit]
    print(
        f"[Mem0 2.2.1] Building packets for {len(cohort)} histories (workers={args.workers})...",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        for idx, h in enumerate(cohort, 1):
            rec = _process_history(h, openrouter_key=openrouter_key, openai_key=openai_key)
            results.append(rec)
            print(
                f"  [{idx:02d}/{len(cohort)}] {rec['history_id']} ({rec['family']}) "
                f"batches={rec['n_batches']} added={rec['n_memories_added']} "
                f"errs={rec['write_errors']} write={rec['write_s']}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    _process_history, h, openrouter_key=openrouter_key, openai_key=openai_key
                ): h["history_id"]
                for h in cohort
            }
            done = 0
            for fut in as_completed(futs):
                rec = fut.result()
                results.append(rec)
                done += 1
                print(
                    f"  [{done:02d}/{len(cohort)}] {rec['history_id']} ({rec['family']}) "
                    f"batches={rec['n_batches']} added={rec['n_memories_added']} "
                    f"errs={rec['write_errors']} write={rec['write_s']}s",
                    flush=True,
                )

    all_lat = [ms for r in results for ms in r["search_lat_ms"]]
    p2k: dict[str, str] = {}
    p4k: dict[str, str] = {}
    for r in results:
        p2k.update(r["packets_2048"])
        p4k.update(r["packets_4096"])

    bundle = {
        "system": "mem0_2_2_1",
        "track": "B",
        "n_histories": len(results),
        "n_questions": len(p2k),
        "total_write_s": round(sum(r["write_s"] for r in results), 2),
        "total_batches": sum(r["n_batches"] for r in results),
        "total_memories_added": sum(r["n_memories_added"] for r in results),
        "total_write_errors": sum(r["write_errors"] for r in results),
        "search_p50_ms": round(float(np.percentile(all_lat, 50)), 2) if all_lat else 0.0,
        "search_p95_ms": round(float(np.percentile(all_lat, 95)), 2) if all_lat else 0.0,
        "packets": {"2048": p2k, "4096": p4k},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Mem0 2.2.1 DONE] Qs={len(p2k)} added={bundle['total_memories_added']} "
        f"write={bundle['total_write_s']}s search_p50={bundle['search_p50_ms']}ms "
        f"p95={bundle['search_p95_ms']}ms -> {OUT_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
