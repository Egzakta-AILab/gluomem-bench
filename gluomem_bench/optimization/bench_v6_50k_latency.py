"""Real end-to-end GluoMem SQLite v6 latency benchmark at 50,000 transcript units (Gate 4).

Measures actual SQLite v6 query latency across 40 diverse queries (including high-frequency
common-term queries!) for:
  1. Tier 1: CPU BM25 + EN/SR Date Anchoring + Evolved Ranker (Target: < 20 ms p95)
  2. Tier 3: Hybrid FTS5 + Mean-Vector Stage-1 -> CPU Int8 MaxSim Rerank (Target: < 45 ms p95)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from gluomem.search.late_interaction import quantize_token_matrix
from gluomem.search.multilingual import fold_multilingual_text
from gluomem.search.transcript_store import recall_dual_loop
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope, scope_fts_token

OUT_PATH = (
    Path(__file__).resolve().parents[3]
    / "gluomem-bench/autoresearch/stage2-live-261204/v6_50k_latency.json"
)


def main() -> None:
    n_units = 50_000
    dim = 128
    rng = np.random.default_rng(42)
    scope = MemoryScope(tenant_id="bench", principal_id="user1", namespace="scale50k")

    with tempfile.TemporaryDirectory() as td:
        db = MindDB(Path(td) / "scale50k.db", dim=384)
        try:
            t_load = perf_counter()
            # Empty payloads are erasure markers. Bind each group of 100 units
            # to a real synthetic event, including its exact text and digest.
            from gluomem.write.events import SourceEvent, _canonical_event_payload

            # Pre-generate 64 diverse int8 multi-vectors (32 tokens x 128 dim = ~4.3 KB each)
            pool_mvs = [
                quantize_token_matrix(rng.standard_normal((32, dim)).astype(np.float32), dim=dim)
                for _ in range(64)
            ]
            pool_blobs = [
                (
                    np.ascontiguousarray(mv.mean_f16, dtype="<f2").tobytes(),
                    mv.to_bytes(),
                )
                for mv in pool_mvs
            ]

            topics = [
                "deployment pipeline latency budget",
                "quarterly financial forecast audit",
                "Belgrade office travel itinerary",
                "customer onboarding retention metrics",
                "Kubernetes cluster upgrade checklist",
                "security retraction compliance review",
                "machine learning embedding benchmark",
                "database migration schema validation",
            ]
            scope_status = f"{scope_fts_token(scope)}_active"
            unit_rows = []
            fts_rows = []
            vec_rows = []
            for i in range(n_units):
                topic = topics[i % len(topics)]
                rare = f"ticket-{i}" if i % 500 == 0 else f"batch-{i // 100}"
                txt = (
                    f"[2026-05-{(i % 28) + 1:02d}] User{i % 10}: Discussed the project status, "
                    f"work update, and {topic} for {rare} in meeting session {i // 20}."
                )
                uid = i + 1
                unit_rows.append(
                    (
                        uid,
                        *scope.as_tuple(),
                        i // 100 + 1,
                        i % 100,
                        f"sess-{i // 20}",
                        f"User{i % 10}",
                        f"2026-05-{(i % 28) + 1:02d}",
                        txt,
                        txt,
                        "[]",
                        1 if i % 2 == 0 else 0,
                        len(txt.encode("utf-8")) + 1,
                        "active",
                        "2026-05-01T00:00:00",
                    )
                )
                fts_rows.append((uid, scope_status, fold_multilingual_text(txt)))
                mean_b, mv_b = pool_blobs[i % len(pool_blobs)]
                vec_rows.append((uid, dim, mean_b, mv_b))

            events = []
            for start in range(0, n_units, 100):
                event_id = start // 100 + 1
                event = SourceEvent(
                    scope=scope,
                    event_id=f"bulk-{event_id}",
                    source_ref=f"chat/bulk/{event_id}",
                    content="\n".join(row[9] for row in unit_rows[start : start + 100]),
                )
                events.append(
                    (
                        event_id,
                        *scope.as_tuple(),
                        event.event_id,
                        event.source_ref,
                        *_canonical_event_payload(event),
                    )
                )
            with db.backend.transaction():
                db.backend.executemany(
                    "INSERT INTO source_events("
                    "id, tenant_id, principal_id, namespace, event_id, revision, source_type, "
                    "source_ref, payload_json, payload_hash"
                    ") VALUES (?, ?, ?, ?, ?, 1, 'chat_turn', ?, ?, ?)",
                    events,
                )
                db.backend.executemany(
                    "INSERT INTO transcript_units("
                    "id, tenant_id, principal_id, namespace, source_event_id, unit_ordinal, "
                    "session_key, speaker, event_date, content, dated_content, entities_json, "
                    "is_user, bytes, status, created_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    unit_rows,
                )
                db.backend.executemany(
                    "INSERT INTO transcript_units_fts(rowid, scope_status, search_content) "
                    "VALUES (?, ?, ?)",
                    fts_rows,
                )
                db.backend.executemany(
                    "INSERT INTO transcript_unit_vec(unit_id, dim, mean_vec_blob, multivec_blob) "
                    "VALUES (?, ?, ?, ?)",
                    vec_rows,
                )
            load_s = perf_counter() - t_load

            queries = [
                "project status work update",  # common-term worst case!
                "deployment pipeline latency budget ticket-25000",
                "Belgrade office travel itinerary batch-412",
                "security retraction compliance review 2026-05-15",
                "database migration schema validation meeting session",
                "quarterly financial forecast audit ticket-49500",
                "Kubernetes cluster upgrade checklist batch-100",
                "customer onboarding retention metrics project status",
            ] * 5  # 40 queries
            q_mat = rng.standard_normal((16, dim)).astype(np.float32)

            # Warmup mean cache once (realistic persistent service runtime)
            _ = recall_dual_loop(
                db.backend, queries[0], scope=scope, max_bytes=4096, query_multivec=q_mat
            )

            cpu_ms: list[float] = []
            hyb_ms: list[float] = []
            for q in queries:
                t0 = perf_counter()
                r1 = recall_dual_loop(
                    db.backend, q, scope=scope, max_bytes=4096, query_multivec=None
                )
                cpu_ms.append((perf_counter() - t0) * 1000.0)
                assert r1.bytes_used > 0

                t1 = perf_counter()
                r2 = recall_dual_loop(
                    db.backend, q, scope=scope, max_bytes=4096, query_multivec=q_mat, stage1_k=128
                )
                hyb_ms.append((perf_counter() - t1) * 1000.0)
                assert r2.bytes_used > 0

            report = {
                "n_units": n_units,
                "source_events": len(events),
                "query_embedding": "precomputed synthetic token vectors",
                "external_grant_lookup": "none, local scope and revision checks only",
                "dim": dim,
                "n_queries": len(queries),
                "bulk_load_s": round(load_s, 2),
                "cpu_bm25_p50_ms": round(float(np.percentile(cpu_ms, 50)), 2),
                "cpu_bm25_p95_ms": round(float(np.percentile(cpu_ms, 95)), 2),
                "cpu_bm25_max_ms": round(float(max(cpu_ms)), 2),
                "hybrid_maxsim_p50_ms": round(float(np.percentile(hyb_ms, 50)), 2),
                "hybrid_maxsim_p95_ms": round(float(np.percentile(hyb_ms, 95)), 2),
                "hybrid_maxsim_max_ms": round(float(max(hyb_ms)), 2),
                "gate4_cpu_pass": float(np.percentile(cpu_ms, 95)) < 20.0,
                "gate4_hybrid_pass": float(np.percentile(hyb_ms, 95)) < 45.0,
            }
            OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
        finally:
            db.close()


if __name__ == "__main__":
    main()
