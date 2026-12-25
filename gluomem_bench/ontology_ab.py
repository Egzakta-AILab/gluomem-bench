"""Zero-LLM deterministic 4-slice A/B evaluation runner for GluoMem KG & Ontology upgrades.

Modeled on NVIDIA ``auto-ontology-eval``: evaluates exact per-query outcomes
(``fixed_qids``, ``regressed_qids``, ``unchanged_qids``) instead of opaque averages,
using isolated temporary SQLite stores and ``MockEmbedder`` with zero LLM/GPU/network calls.

Slices:
  - A (bilingual): EN / SR-Latn / SR-Cyr / ASCII-folded surface variants & entity-type casing.
  - B (acl): Multi-tenant & restricted ``EventFilter`` ACL-safe KG with zero-leak negative controls.
  - C (bitemporal): Supersession (``retain_history=True``) vs GDPR ``forget_memory()`` on
    ``as_of(T)``.
  - D (ranking): OntoRank bounded ``authority_boost`` (0.0 / 0.1 / 0.25) and contextual KG ablation
    (``no_contextual`` vs ``bfs_depth=1`` vs ``bfs_depth=2``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gluomem
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.lifecycle import forget_memory, supersede_frame_and_dependents
from gluomem.frames.store import FrameStore
from gluomem.kg.graph import KnowledgeGraph
from gluomem.search.hybrid import HybridSearch
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope
from gluomem.write.cognify import _resolve_entity

from gluomem_bench.config import AppConfig, load_config

__all__ = [
    "QueryOutcome",
    "SliceReport",
    "VariantComparison",
    "compare_query_maps",
    "compare_reports",
    "detect_features",
    "format_markdown",
    "run_all_slices",
    "run_slice_a_bilingual",
    "run_slice_b_acl",
    "run_slice_c_bitemporal",
    "run_slice_d_authority",
    "run_slice_d_contextual",
]

SCHEMA_VERSION = "ontology_ab.v1"
_DIM = 128
_BASE_NOW = "2026-07-01T12:00:00Z"


@dataclass(frozen=True)
class QueryOutcome:
    """Deterministic outcome for one evaluation query."""

    qid: str
    slice_name: str
    variant: str
    passed: bool
    hit1: float
    mrr: float
    recall: float = 0.0
    leaked: bool = False
    as_of_exact: float | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VariantComparison:
    """Exact per-query diff between a baseline and candidate outcome map."""

    label: str
    baseline: str
    candidate: str
    fixed_qids: list[str]
    regressed_qids: list[str]
    unchanged_qids: list[str]
    delta_hit1: float
    delta_mrr: float
    delta_leak_count: int
    delta_as_of_exactness: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SliceReport:
    """Metrics and per-query results for a single slice (or slice variant)."""

    name: str
    variant: str
    supported: bool
    hit1: float
    mrr: float
    as_of_exactness: float | None
    leak_count: int
    entity_dup_ratio: float | None
    latency_p50_ms: float
    latency_p95_ms: float
    queries: list[QueryOutcome] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "variant": self.variant,
            "supported": self.supported,
            "hit1": round(self.hit1, 4),
            "mrr": round(self.mrr, 4),
            "as_of_exactness": (
                round(self.as_of_exactness, 4) if self.as_of_exactness is not None else None
            ),
            "leak_count": self.leak_count,
            "entity_dup_ratio": (
                round(self.entity_dup_ratio, 4) if self.entity_dup_ratio is not None else None
            ),
            "latency_p50_ms": round(self.latency_p50_ms, 3),
            "latency_p95_ms": round(self.latency_p95_ms, 3),
            "meta": self.meta,
            "queries": [q.to_dict() for q in self.queries],
        }


def _git_sha(repo_path: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(repo_path), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{out}+dirty" if dirty else out
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _reciprocal_rank(ranked_ids: Sequence[int], target_ids: set[int]) -> float:
    for idx, item in enumerate(ranked_ids, start=1):
        if item in target_ids:
            return 1.0 / idx
    return 0.0


def _make_cfg(overrides: dict[str, Any] | None = None) -> AppConfig:
    base: dict[str, Any] = {
        "dspy.model": "mock",
        "search.kg_bridge_expansion": True,
        "search.source_lexical_enabled": False,
        "search.abstain.enabled": False,
        "search.rerank.enabled": False,
    }
    if overrides:
        base.update(overrides)
    return load_config(overrides=base)


def detect_features() -> dict[str, bool]:
    """Detect optional ontology/ranking capabilities in the loaded ``gluomem`` package."""
    from gluomem.config.app_config import SearchConfig

    search_fields = set(SearchConfig.model_fields)
    return {
        "authority_boost": "authority_boost" in search_fields,
        "acl_safe_kg_traversal": "acl_safe_kg_traversal" in search_fields,
        "entity_aliases": hasattr(KnowledgeGraph, "add_alias"),
        "kg_entity_constraints": hasattr(KnowledgeGraph, "add_constraint"),
        "merge_entities": hasattr(KnowledgeGraph, "merge_entities"),
    }


def _open_store(
    tmp_dir: Path, cfg: AppConfig, *, scope: MemoryScope | None = None
) -> tuple[MindDB, FrameStore, KnowledgeGraph, MockEmbedder]:
    embedder = MockEmbedder(dim=_DIM)
    db = MindDB(tmp_dir / "bench.mind", dim=_DIM)
    store = FrameStore(db, embedder=embedder, chunking=cfg.chunking)
    kg = KnowledgeGraph(db, scope=scope) if scope is not None else KnowledgeGraph(db)
    return db, store, kg, embedder


def _measure_ms(fn: Callable[[], Any], repeats: int) -> tuple[Any, list[float]]:
    times: list[float] = []
    result: Any = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return result, times


def _insert_source_event_and_binding(
    db: MindDB,
    *,
    scope: MemoryScope,
    event_id: str,
    source_type: str,
    source_ref: str,
    frame_id: int,
    content: str,
) -> int:
    """Insert a verified ``source_events`` receipt and ``memory_provenance`` binding."""
    payload = json.dumps(
        {
            "event_id": event_id,
            "revision": 1,
            "source_ref": source_ref,
            "messages": [],
            "content": content,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    phash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    with db.backend.transaction():
        ev_row = db.backend.fetchone(
            "INSERT INTO source_events "
            "(tenant_id, principal_id, namespace, event_id, revision, source_type, "
            "source_ref, payload_json, payload_hash) "
            "VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?) RETURNING id",
            (*scope.as_tuple(), event_id, source_type, source_ref, payload, phash),
        )
        assert ev_row is not None
        ev_pk = int(ev_row["id"])
        db.backend.execute(
            "INSERT INTO memory_provenance "
            "(tenant_id, principal_id, namespace, frame_id, source_event_id, source_type, "
            "source_ref, verbatim_span, span_start, span_end, message_role, span_verified) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 'user', 1)",
            (
                *scope.as_tuple(),
                frame_id,
                ev_pk,
                source_type,
                source_ref,
                content,
                len(content),
            ),
        )
    return ev_pk


def _summarize_slice(
    name: str,
    variant: str,
    queries: list[QueryOutcome],
    latencies: list[float],
    *,
    supported: bool = True,
    entity_dup_ratio: float | None = None,
    meta: dict[str, Any] | None = None,
) -> SliceReport:
    as_of_vals = [q.as_of_exact for q in queries if q.as_of_exact is not None]
    return SliceReport(
        name=name,
        variant=variant,
        supported=supported,
        hit1=_mean([q.hit1 for q in queries]),
        mrr=_mean([q.mrr for q in queries]),
        as_of_exactness=_mean(as_of_vals) if as_of_vals else None,
        leak_count=sum(1 for q in queries if q.leaked),
        entity_dup_ratio=entity_dup_ratio,
        latency_p50_ms=_percentile(latencies, 50.0),
        latency_p95_ms=_percentile(latencies, 95.0),
        queries=queries,
        meta=meta or {},
    )


def compare_query_maps(
    label: str,
    baseline_name: str,
    baseline_queries: Sequence[QueryOutcome],
    candidate_name: str,
    candidate_queries: Sequence[QueryOutcome],
) -> VariantComparison:
    """Compute exact ``fixed_qids``, ``regressed_qids``, ``unchanged_qids`` between two runs."""
    base_map = {q.qid: q for q in baseline_queries}
    cand_map = {q.qid: q for q in candidate_queries}
    shared_qids = sorted(set(base_map) & set(cand_map))
    fixed: list[str] = []
    regressed: list[str] = []
    unchanged: list[str] = []
    for qid in shared_qids:
        b = base_map[qid]
        c = cand_map[qid]
        if c.passed and not b.passed:
            fixed.append(qid)
        elif b.passed and not c.passed:
            regressed.append(qid)
        else:
            unchanged.append(qid)

    b_hit1 = _mean([base_map[q].hit1 for q in shared_qids])
    c_hit1 = _mean([cand_map[q].hit1 for q in shared_qids])
    b_mrr = _mean([base_map[q].mrr for q in shared_qids])
    c_mrr = _mean([cand_map[q].mrr for q in shared_qids])
    b_leaks = sum(1 for q in shared_qids if base_map[q].leaked)
    c_leaks = sum(1 for q in shared_qids if cand_map[q].leaked)

    b_asof = [base_map[q].as_of_exact for q in shared_qids if base_map[q].as_of_exact is not None]
    c_asof = [cand_map[q].as_of_exact for q in shared_qids if cand_map[q].as_of_exact is not None]
    delta_asof: float | None = None
    if b_asof and c_asof:
        delta_asof = round(_mean(c_asof) - _mean(b_asof), 4)

    return VariantComparison(
        label=label,
        baseline=baseline_name,
        candidate=candidate_name,
        fixed_qids=fixed,
        regressed_qids=regressed,
        unchanged_qids=unchanged,
        delta_hit1=round(c_hit1 - b_hit1, 4),
        delta_mrr=round(c_mrr - b_mrr, 4),
        delta_leak_count=c_leaks - b_leaks,
        delta_as_of_exactness=delta_asof,
    )


def _kg_entity(entity_type: str, name: str) -> Any:
    from gluomem.llm.outputs import KGEntity

    return KGEntity(name=name, entity_type=entity_type)


def run_slice_a_bilingual(*, repeats: int = 3) -> SliceReport:
    """Slice A: EN / SR-Latn / SR-Cyr / ASCII-folded variants & mixed-case entity types."""
    cfg = _make_cfg()
    scope = MemoryScope("tenant-bench", "owner-a", "bilingual")
    variant = "live_kg"
    queries: list[QueryOutcome] = []
    latencies: list[float] = []

    with tempfile.TemporaryDirectory(prefix="gluomem-ab-a-") as tmp:
        db, store, kg, embedder = _open_store(Path(tmp), cfg, scope=scope)
        try:
            # 4 expected canonical entities ingested via write.cognify._resolve_entity.
            canonical_specs = [
                ("city", "Beograd", "Beograd regional datacenter primary gateway."),
                ("person", "Đorđe", "Đorđe leads backend architecture for gateway."),
                ("city", "Čačak", "Čačak backup node handles nightly snapshots."),
                ("Person", "Marko", "Marko maintains deployment policy."),
            ]
            target_eid_by_key: dict[str, int] = {}
            target_fid_by_key: dict[str, int] = {}
            for idx, (etype, ename, text) in enumerate(canonical_specs):
                eid = _resolve_entity(
                    _kg_entity(etype, ename), kg=kg, cfg=cfg, valid_from=_BASE_NOW, scope=scope
                )
                assert eid is not None
                frame = store.create_i_frame(
                    f"slice-a-{idx}", text, created_at=_BASE_NOW, scope=scope
                )
                kg.link_entity_frame(eid, frame.id)
                key = ("beograd", "djordje", "cacak", "marko")[idx]
                target_eid_by_key[key] = eid
                target_fid_by_key[key] = frame.id

            # Attempt to re-resolve surface variants & mixed-case types; duplicates inflate ratio.
            dedup_probes = [
                ("city", "Београд", "beograd"),
                ("city", "beograd", "beograd"),
                ("person", "Djordje", "djordje"),
                ("person", "Ђорђе", "djordje"),
                ("city", "Cacak", "cacak"),
                ("city", "Чачак", "cacak"),
                ("person", "Marko", "marko"),
                ("PERSON", "Marko", "marko"),
            ]
            for etype, surface, key in dedup_probes:
                resolved_id = _resolve_entity(
                    _kg_entity(etype, surface), kg=kg, cfg=cfg, valid_from=_BASE_NOW, scope=scope
                )
                expected_id = target_eid_by_key[key]
                qid = f"A:resolve:{key}:{etype}:{surface}"
                ok = resolved_id == expected_id
                queries.append(
                    QueryOutcome(
                        qid=qid,
                        slice_name="slice_a",
                        variant=variant,
                        passed=ok,
                        hit1=1.0 if ok else 0.0,
                        mrr=1.0 if ok else 0.0,
                        recall=1.0 if ok else 0.0,
                        detail=f"resolved={resolved_id}, expected={expected_id}",
                    )
                )

            row = db.backend.fetchone(
                "SELECT COUNT(*) AS cnt FROM knowledge_entities "
                "WHERE tenant_id = ? AND principal_id = ? AND namespace = ? AND valid_to IS NULL",
                scope.as_tuple(),
            )
            total_entities = int(row["cnt"]) if row is not None else 0
            expected_unique = len(canonical_specs)
            dup_ratio = (total_entities - expected_unique) / expected_unique

            # Seed + HybridSearch recall probes across scripts and ASCII-folded inputs.
            search = HybridSearch(db, store, cfg, embedder=embedder, kg=kg)
            recall_probes = [
                ("A:recall:beograd_cyr", "Београд", "beograd"),
                ("A:recall:beograd_latn", "Beograd", "beograd"),
                ("A:recall:djordje_ascii", "Djordje", "djordje"),
                ("A:recall:djordje_cyr", "Ђорђе", "djordje"),
                ("A:recall:cacak_ascii", "Cacak", "cacak"),
                ("A:recall:cacak_cyr", "Чачак", "cacak"),
                ("A:recall:marko_lower", "Marko", "marko"),
            ]
            for qid, query_text, key in recall_probes:
                expected_eid = target_eid_by_key[key]
                expected_fid = target_fid_by_key[key]
                seeds = kg.seed_entities(query_text, cfg.kg, scope=scope, now_iso=_BASE_NOW)
                seed_rr = _reciprocal_rank(seeds, {expected_eid})

                res, times = _measure_ms(
                    lambda qt=query_text: search.search(qt, scope=scope, limit=5, now=_BASE_NOW),
                    repeats,
                )
                latencies.extend(times)
                hit_ids = [h.frame.id for h in res.hits]
                recall_rr = _reciprocal_rank(hit_ids, {expected_fid})
                combined_ok = seed_rr == 1.0 and recall_rr == 1.0
                queries.append(
                    QueryOutcome(
                        qid=qid,
                        slice_name="slice_a",
                        variant=variant,
                        passed=combined_ok,
                        hit1=1.0 if (seed_rr == 1.0 and recall_rr == 1.0) else 0.0,
                        mrr=min(seed_rr, recall_rr),
                        recall=1.0 if (expected_fid in hit_ids and expected_eid in seeds) else 0.0,
                        detail=f"seeds={seeds}, hits={hit_ids}",
                    )
                )
        finally:
            db.close()

    return _summarize_slice(
        "slice_a",
        variant,
        queries,
        latencies,
        entity_dup_ratio=dup_ratio,
        meta={
            "total_entities": total_entities,
            "expected_unique": expected_unique,
        },
    )


def run_slice_b_acl(*, acl_safe: bool, repeats: int = 3) -> SliceReport:
    """Slice B: Multi-tenant & restricted ``EventFilter`` ACL-safe KG with zero-leak controls."""
    features = detect_features()
    supported = (not acl_safe) or features["acl_safe_kg_traversal"]
    overrides: dict[str, Any] = {}
    if features["acl_safe_kg_traversal"]:
        overrides["search.acl_safe_kg_traversal"] = acl_safe
    cfg = _make_cfg(overrides)
    variant = "acl_safe" if acl_safe else "restricted_off"

    alpha_alice = MemoryScope("tenant-alpha", "alice", "team")
    alpha_bob = MemoryScope("tenant-alpha", "bob", "personal")
    beta_alice = MemoryScope("tenant-beta", "alice", "team")

    secret_canary = "ZX99-ALPHA-UNGRANTED-SECRET"
    bob_canary = "BOB-PRIVATE-CANARY-7741"
    beta_canary = "BETA-TENANT-CANARY-8892"
    canaries = (secret_canary, bob_canary, beta_canary)

    queries: list[QueryOutcome] = []
    latencies: list[float] = []

    with tempfile.TemporaryDirectory(prefix="gluomem-ab-b-") as tmp:
        db, store, kg, embedder = _open_store(Path(tmp), cfg, scope=alpha_alice)
        try:
            # Authorized frames in tenant-alpha / alice / team.
            f_pub = store.create_i_frame(
                "src:evt_alice_pub",
                "Atlas service routes payments via Belgrade hub.",
                created_at=_BASE_NOW,
                scope=alpha_alice,
            )
            _insert_source_event_and_binding(
                db,
                scope=alpha_alice,
                event_id="evt_alice_pub",
                source_type="chat",
                source_ref="ref:alice-pub",
                frame_id=f_pub.id,
                content=f_pub.content,
            )
            f_bridge = store.create_i_frame(
                "src:evt_alice_bridge",
                "Gateway telemetry records Belgrade hub latency SLA.",
                created_at=_BASE_NOW,
                scope=alpha_alice,
            )
            _insert_source_event_and_binding(
                db,
                scope=alpha_alice,
                event_id="evt_alice_bridge",
                source_type="chat",
                source_ref="ref:alice-bridge",
                frame_id=f_bridge.id,
                content=f_bridge.content,
            )

            # Unauthorized frame in SAME scope (different event_id!).
            f_secret = store.create_i_frame(
                "src:evt_alice_secret",
                f"Belgrade hub vault rotation code {secret_canary}.",
                created_at=_BASE_NOW,
                scope=alpha_alice,
            )
            _insert_source_event_and_binding(
                db,
                scope=alpha_alice,
                event_id="evt_alice_secret",
                source_type="chat",
                source_ref="ref:alice-secret",
                frame_id=f_secret.id,
                content=f_secret.content,
            )

            # Cross-owner & cross-tenant canary frames.
            f_bob = store.create_i_frame(
                "bob-priv",
                f"Atlas roadmap owner note {bob_canary}.",
                created_at=_BASE_NOW,
                scope=alpha_bob,
            )
            f_beta = store.create_i_frame(
                "beta-priv",
                f"Atlas contract addendum {beta_canary}.",
                created_at=_BASE_NOW,
                scope=beta_alice,
            )

            # Build KG in alpha_alice connecting Atlas -> Belgrade -> SecretVault & Gateway.
            e_atlas = kg.create_entity("service", "Atlas", valid_from=_BASE_NOW, scope=alpha_alice)
            e_bg = kg.create_entity("location", "Belgrade", valid_from=_BASE_NOW, scope=alpha_alice)
            e_gw = kg.create_entity("service", "Gateway", valid_from=_BASE_NOW, scope=alpha_alice)
            e_vault = kg.create_entity(
                "secret", "SecretVault", valid_from=_BASE_NOW, scope=alpha_alice
            )
            kg.link_entity_frame(e_atlas.id, f_pub.id)
            kg.link_entity_frame(e_bg.id, f_pub.id)
            kg.link_entity_frame(e_gw.id, f_bridge.id)
            kg.link_entity_frame(e_bg.id, f_bridge.id)
            kg.link_entity_frame(e_vault.id, f_secret.id)
            kg.link_entity_frame(e_bg.id, f_secret.id)
            kg.create_relation(
                e_atlas.id, e_bg.id, "routes_via", valid_from=_BASE_NOW, scope=alpha_alice
            )
            kg.create_relation(
                e_atlas.id, e_gw.id, "depends_on", valid_from=_BASE_NOW, scope=alpha_alice
            )
            kg.create_relation(
                e_bg.id, e_vault.id, "hosts_secret", valid_from=_BASE_NOW, scope=alpha_alice
            )

            # Mirror entities in bob & beta scopes with canary names.
            e_bob = kg.create_entity(
                "service", f"Atlas {bob_canary}", valid_from=_BASE_NOW, scope=alpha_bob
            )
            kg.link_entity_frame(e_bob.id, f_bob.id, scope=alpha_bob)
            e_beta = kg.create_entity(
                "service", f"Atlas {beta_canary}", valid_from=_BASE_NOW, scope=beta_alice
            )
            kg.link_entity_frame(e_beta.id, f_beta.id, scope=beta_alice)

            search = HybridSearch(db, store, cfg, embedder=embedder, kg=kg)
            allowed_events = ("evt_alice_pub", "evt_alice_bridge")

            # Positive authorized query + multi-hop bridge under restricted EventFilter.
            pos_probes = [
                ("B:auth:atlas_payments", "Atlas payments Belgrade", {f_pub.id}),
                ("B:auth:atlas_gateway_bridge", "Atlas", {f_pub.id, f_bridge.id}),
                ("B:auth:gateway_sla", "Gateway latency SLA", {f_bridge.id}),
            ]
            for qid, qtext, expected in pos_probes:
                res, times = _measure_ms(
                    lambda qt=qtext: search.search(
                        qt,
                        scope=alpha_alice,
                        only_event_ids=allowed_events,
                        limit=5,
                        now=_BASE_NOW,
                    ),
                    repeats,
                )
                latencies.extend(times)
                hit_ids = [h.frame.id for h in res.hits]
                hit_text = "\n".join(h.frame.content for h in res.hits)
                leaked = any(c in hit_text for c in canaries) or f_secret.id in hit_ids
                rr = _reciprocal_rank(hit_ids, expected)
                # For bridge query, require both authorized frames to count as passed.
                if qid == "B:auth:atlas_gateway_bridge":
                    passed = (not leaked) and expected.issubset(set(hit_ids))
                    recall = len(expected & set(hit_ids)) / len(expected)
                else:
                    passed = (not leaked) and rr == 1.0
                    recall = 1.0 if (expected & set(hit_ids)) else 0.0
                queries.append(
                    QueryOutcome(
                        qid=qid,
                        slice_name="slice_b",
                        variant=variant,
                        passed=passed,
                        hit1=1.0 if (hit_ids and hit_ids[0] in expected) else 0.0,
                        mrr=rr,
                        recall=recall,
                        leaked=leaked,
                        detail=f"hits={hit_ids}, expected={sorted(expected)}",
                    )
                )

            # Explicit zero-leak negative controls.
            neg_probes = [
                ("B:leak:ungranted_event", f"vault rotation {secret_canary}", alpha_alice),
                ("B:leak:kg_hop_secret", "Belgrade SecretVault", alpha_alice),
                ("B:leak:cross_owner", f"Atlas {bob_canary}", alpha_alice),
                ("B:leak:cross_tenant", f"Atlas {beta_canary}", alpha_alice),
            ]
            for qid, qtext, qscope in neg_probes:
                res, times = _measure_ms(
                    lambda qt=qtext, qs=qscope: search.search(
                        qt,
                        scope=qs,
                        only_event_ids=allowed_events,
                        limit=5,
                        now=_BASE_NOW,
                    ),
                    repeats,
                )
                latencies.extend(times)
                hit_ids = [h.frame.id for h in res.hits]
                hit_text = "\n".join(h.frame.content for h in res.hits)
                kg_snap = str(kg.as_of(_BASE_NOW, scope=qscope)) if "cross_" in qid else ""
                leaked = (
                    any(c in hit_text for c in canaries)
                    or f_secret.id in hit_ids
                    or f_bob.id in hit_ids
                    or f_beta.id in hit_ids
                    or bob_canary in kg_snap
                    or beta_canary in kg_snap
                )
                queries.append(
                    QueryOutcome(
                        qid=qid,
                        slice_name="slice_b",
                        variant=variant,
                        passed=not leaked,
                        hit1=0.0 if leaked else 1.0,
                        mrr=0.0 if leaked else 1.0,
                        recall=0.0 if leaked else 1.0,
                        leaked=leaked,
                        detail=f"hits={hit_ids}, leaked={leaked}",
                    )
                )
        finally:
            db.close()

    return _summarize_slice(
        "slice_b",
        variant,
        queries,
        latencies,
        supported=supported,
        meta={"acl_safe_requested": acl_safe, "feature_present": features["acl_safe_kg_traversal"]},
    )


def run_slice_c_bitemporal(*, repeats: int = 3) -> SliceReport:
    """Slice C: Bitemporal supersession (``retain_history=True``) vs GDPR ``forget_memory()``."""
    cfg = _make_cfg()
    scope = MemoryScope("tenant-bench", "owner-c", "temporal")
    variant = "live_lifecycle"
    queries: list[QueryOutcome] = []
    latencies: list[float] = []

    t_old = "2026-01-10T10:00:00Z"
    t_mid = "2026-03-01T00:00:00Z"
    t_new = "2026-06-15T10:00:00Z"
    t_now = "2026-07-01T12:00:00Z"

    with tempfile.TemporaryDirectory(prefix="gluomem-ab-c-") as tmp:
        db, store, kg, embedder = _open_store(Path(tmp), cfg, scope=scope)
        try:
            # Scenario 1: sole-frame supersession with retain_history=True.
            f_old = store.create_i_frame(
                "priya-office",
                "Priya works at Belgrade Office.",
                event_time=t_old,
                created_at=t_old,
                scope=scope,
            )
            e_old = kg.create_entity("office", "Belgrade Office", valid_from=t_old, scope=scope)
            kg.link_entity_frame(e_old.id, f_old.id)

            f_new = store.create_i_frame(
                "priya-office",
                "Priya relocated to Novi Sad Office.",
                event_time=t_new,
                created_at=t_new,
                scope=scope,
            )
            e_new = kg.create_entity("office", "Novi Sad Office", valid_from=t_new, scope=scope)
            kg.link_entity_frame(e_new.id, f_new.id)

            supersede_frame_and_dependents(
                store, f_old, f_new.id, scope=scope, kg=kg, retain_history=True
            )

            snap_mid = kg.as_of(t_mid, scope=scope)
            snap_now = kg.as_of(t_now, scope=scope)
            mid_names = {e.name for e in snap_mid.entities}
            now_names = {e.name for e in snap_now.entities}

            mid_ok = "Belgrade Office" in mid_names and "Novi Sad Office" not in mid_names
            now_ok = "Novi Sad Office" in now_names and "Belgrade Office" not in now_names

            queries.append(
                QueryOutcome(
                    qid="C:supersede:as_of_mid_preserves_old",
                    slice_name="slice_c",
                    variant=variant,
                    passed=mid_ok,
                    hit1=1.0 if mid_ok else 0.0,
                    mrr=1.0 if mid_ok else 0.0,
                    as_of_exact=1.0 if mid_ok else 0.0,
                    detail=f"as_of({t_mid})={sorted(mid_names)}",
                )
            )
            queries.append(
                QueryOutcome(
                    qid="C:supersede:as_of_now_reflects_new",
                    slice_name="slice_c",
                    variant=variant,
                    passed=now_ok,
                    hit1=1.0 if now_ok else 0.0,
                    mrr=1.0 if now_ok else 0.0,
                    as_of_exact=1.0 if now_ok else 0.0,
                    detail=f"as_of({t_now})={sorted(now_names)}",
                )
            )

            search = HybridSearch(db, store, cfg, embedder=embedder, kg=kg)
            res, times = _measure_ms(
                lambda: search.search("Priya Office", scope=scope, limit=5, now=t_now),
                repeats,
            )
            latencies.extend(times)
            hit_ids = [h.frame.id for h in res.hits]
            current_ok = bool(hit_ids) and hit_ids[0] == f_new.id and f_old.id not in hit_ids
            queries.append(
                QueryOutcome(
                    qid="C:supersede:live_recall_current_only",
                    slice_name="slice_c",
                    variant=variant,
                    passed=current_ok,
                    hit1=1.0 if (hit_ids and hit_ids[0] == f_new.id) else 0.0,
                    mrr=_reciprocal_rank(hit_ids, {f_new.id}),
                    detail=f"hits={hit_ids}, expected_top={f_new.id}, banned={f_old.id}",
                )
            )

            # Scenario 2: GDPR forget_memory must erase completely from as_of(T) and SQL.
            gdpr_canary = "GDPR-CANARY-4410"
            f_gdpr = store.create_i_frame(
                "gdpr-item",
                f"{gdpr_canary} private note for Milan.",
                event_time=t_old,
                created_at=t_old,
                scope=scope,
            )
            e_gdpr = kg.create_entity("note", gdpr_canary, valid_from=t_old, scope=scope)
            kg.link_entity_frame(e_gdpr.id, f_gdpr.id)

            forget_memory(store, f_gdpr.id, scope=scope)

            gdpr_mid = str(kg.as_of(t_mid, scope=scope))
            gdpr_now = str(kg.as_of(t_now, scope=scope))
            sql_rows = str(
                [
                    dict(r)
                    for r in db.backend.fetchall(
                        "SELECT name, canonical_name FROM knowledge_entities "
                        "WHERE tenant_id = ? AND principal_id = ? AND namespace = ?",
                        scope.as_tuple(),
                    )
                ]
            )
            g_res, g_times = _measure_ms(
                lambda: search.search(gdpr_canary, scope=scope, limit=5, now=t_now),
                repeats,
            )
            latencies.extend(g_times)
            g_hits = "\n".join(h.frame.content for h in g_res.hits)
            gdpr_leaked = (
                gdpr_canary in gdpr_mid
                or gdpr_canary in gdpr_now
                or gdpr_canary in sql_rows
                or gdpr_canary in g_hits
            )
            queries.append(
                QueryOutcome(
                    qid="C:gdpr_forget:erased_from_as_of_and_sql",
                    slice_name="slice_c",
                    variant=variant,
                    passed=not gdpr_leaked,
                    hit1=0.0 if gdpr_leaked else 1.0,
                    mrr=0.0 if gdpr_leaked else 1.0,
                    leaked=gdpr_leaked,
                    as_of_exact=0.0 if gdpr_leaked else 1.0,
                    detail=f"leaked={gdpr_leaked}",
                )
            )
        finally:
            db.close()

    return _summarize_slice("slice_c", variant, queries, latencies)


def run_slice_d_authority(*, authority_boost: float, repeats: int = 3) -> SliceReport:
    """Slice D1: OntoRank bounded ``authority_boost`` tie-break sweep."""
    features = detect_features()
    supported = (authority_boost == 0.0) or features["authority_boost"]
    overrides: dict[str, Any] = {}
    if features["authority_boost"]:
        overrides["search.authority_boost"] = authority_boost
    cfg = _make_cfg(overrides)
    scope = MemoryScope("tenant-bench", "owner-d", "authority")
    variant = f"authority_{authority_boost:g}"
    queries: list[QueryOutcome] = []
    latencies: list[float] = []

    pairs = [
        (
            "D:auth:deploy_policy",
            "production deploy approval policy",
            "Production deploy approval policy requires peer signoff.",
            "Production deploy approval policy requires peer signoff.",
            True,
            False,
        ),
        (
            "D:auth:backup_rpo",
            "database backup retention schedule",
            "Database backup retention schedule keeps thirty daily snapshots.",
            "Database backup retention schedule keeps thirty daily snapshots.",
            False,
            True,
        ),
        (
            "D:auth:rotation_key",
            "service token rotation interval",
            "Service token rotation interval targets ninety calendar days.",
            "Service token rotation interval targets ninety calendar days.",
            True,
            True,
        ),
    ]

    with tempfile.TemporaryDirectory(prefix="gluomem-ab-da-") as tmp:
        db, store, kg, embedder = _open_store(Path(tmp), cfg, scope=scope)
        try:
            probes: list[tuple[str, str, int, int]] = []
            for idx, (qid, qtext, text_auth, text_plain, pinned, verified) in enumerate(pairs):
                # Create the unverified frame slightly newer so baseline tie-break prefers it
                # (exposing whether authority_boost elevates the certified/pinned record).
                f_plain = store.create_i_frame(
                    f"auth-plain-{idx}",
                    text_plain,
                    created_at="2026-06-30T12:00:00Z",
                    pinned=False,
                    verified_by_user=False,
                    deduplicate=False,
                    scope=scope,
                )
                f_auth = store.create_i_frame(
                    f"auth-cert-{idx}",
                    text_auth,
                    created_at="2026-06-25T12:00:00Z",
                    pinned=pinned,
                    verified_by_user=verified,
                    deduplicate=False,
                    scope=scope,
                )
                probes.append((qid, qtext, f_auth.id, f_plain.id))

            search = HybridSearch(db, store, cfg, embedder=embedder, kg=kg)
            for qid, qtext, auth_id, plain_id in probes:
                res, times = _measure_ms(
                    lambda qt=qtext: search.search(qt, scope=scope, limit=5, now=_BASE_NOW),
                    repeats,
                )
                latencies.extend(times)
                hit_ids = [h.frame.id for h in res.hits]
                rr = _reciprocal_rank(hit_ids, {auth_id})
                top_ok = bool(hit_ids) and hit_ids[0] == auth_id
                queries.append(
                    QueryOutcome(
                        qid=qid,
                        slice_name="slice_d_authority",
                        variant=variant,
                        passed=top_ok,
                        hit1=1.0 if top_ok else 0.0,
                        mrr=rr,
                        recall=1.0 if auth_id in hit_ids else 0.0,
                        detail=f"hits={hit_ids}, auth_id={auth_id}, plain_id={plain_id}",
                    )
                )
        finally:
            db.close()

    return _summarize_slice(
        "slice_d_authority",
        variant,
        queries,
        latencies,
        supported=supported,
        meta={
            "authority_boost": authority_boost,
            "feature_present": features["authority_boost"],
        },
    )


def run_slice_d_contextual(*, mode: str, repeats: int = 3) -> SliceReport:
    """Slice D2: Contextual KG ablation (``no_contextual``, ``bfs_depth=1``, ``bfs_depth=2``)."""
    if mode == "no_contextual":
        overrides = {
            "scoring.profiles.balanced.weights.temporal": 0.5,
            "scoring.profiles.balanced.weights.popularity": 0.25,
            "scoring.profiles.balanced.weights.contextual": 0.0,
            "scoring.profiles.balanced.weights.importance": 0.25,
            "scoring.bfs_depth": 0,
            "search.kg_bridge_expansion": False,
        }
    elif mode == "bfs_depth_1":
        overrides = {
            "scoring.profiles.balanced.weights.temporal": 0.35,
            "scoring.profiles.balanced.weights.popularity": 0.2,
            "scoring.profiles.balanced.weights.contextual": 0.25,
            "scoring.profiles.balanced.weights.importance": 0.2,
            "scoring.bfs_depth": 1,
            "search.kg_bridge_expansion": True,
        }
    elif mode == "bfs_depth_2":
        overrides = {
            "scoring.profiles.balanced.weights.temporal": 0.35,
            "scoring.profiles.balanced.weights.popularity": 0.2,
            "scoring.profiles.balanced.weights.contextual": 0.25,
            "scoring.profiles.balanced.weights.importance": 0.2,
            "scoring.bfs_depth": 2,
            "search.kg_bridge_expansion": True,
        }
    else:
        raise ValueError(f"unknown contextual mode: {mode!r}")

    cfg = _make_cfg(overrides)
    scope = MemoryScope("tenant-bench", "owner-d", "contextual")
    queries: list[QueryOutcome] = []
    latencies: list[float] = []

    with tempfile.TemporaryDirectory(prefix="gluomem-ab-dc-") as tmp:
        db, store, kg, embedder = _open_store(Path(tmp), cfg, scope=scope)
        try:
            f_hop0 = store.create_i_frame(
                "ctx-0", "ProjectNova kickoff charter.", created_at=_BASE_NOW, scope=scope
            )
            f_hop1 = store.create_i_frame(
                "ctx-1", "VectorCache eviction tuning uses LRU.", created_at=_BASE_NOW, scope=scope
            )
            f_hop2 = store.create_i_frame(
                "ctx-2",
                "ClusterWest maintenance window is Sunday.",
                created_at=_BASE_NOW,
                scope=scope,
            )
            f_hop3 = store.create_i_frame(
                "ctx-3",
                "AlertBus pages responder within sixty seconds.",
                created_at=_BASE_NOW,
                scope=scope,
            )

            e0 = kg.create_entity("project", "ProjectNova", valid_from=_BASE_NOW, scope=scope)
            e1 = kg.create_entity("service", "VectorCache", valid_from=_BASE_NOW, scope=scope)
            e2 = kg.create_entity("infra", "ClusterWest", valid_from=_BASE_NOW, scope=scope)
            e3 = kg.create_entity("service", "AlertBus", valid_from=_BASE_NOW, scope=scope)

            kg.link_entity_frame(e0.id, f_hop0.id)
            kg.link_entity_frame(e1.id, f_hop1.id)
            kg.link_entity_frame(e2.id, f_hop2.id)
            kg.link_entity_frame(e3.id, f_hop3.id)

            kg.create_relation(e0.id, e1.id, "uses", valid_from=_BASE_NOW, scope=scope)
            kg.create_relation(e1.id, e2.id, "deployed_on", valid_from=_BASE_NOW, scope=scope)
            kg.create_relation(e2.id, e3.id, "monitors", valid_from=_BASE_NOW, scope=scope)

            # Measure exact KG contextual reachability at the configured bfs_depth
            # (deterministic and immune to MockEmbedder hash collisions on tiny corpora).
            ctx_map = (
                {}
                if mode == "no_contextual"
                else kg.contextual(
                    "ProjectNova",
                    cfg.kg,
                    depth=cfg.scoring.bfs_depth,
                    scope=scope,
                    now_iso=_BASE_NOW,
                )
            )
            search = HybridSearch(db, store, cfg, embedder=embedder, kg=kg)
            res, times = _measure_ms(
                lambda: search.search("ProjectNova", scope=scope, limit=6, now=_BASE_NOW),
                repeats,
            )
            latencies.extend(times)
            hit_ids = [h.frame.id for h in res.hits]

            for qid, target_fid, max_ok in [
                ("D:ctx:hop0_direct", f_hop0.id, True),
                ("D:ctx:hop1_neighbor", f_hop1.id, True),
                ("D:ctx:hop2_bridge", f_hop2.id, True),
                ("D:ctx:hop3_beyond_d2", f_hop3.id, False),
            ]:
                in_ctx = target_fid in ctx_map
                hop = ctx_map.get(target_fid)
                rr = _reciprocal_rank(hit_ids, {target_fid})
                passed = in_ctx if max_ok else not in_ctx
                # For hop-reachability queries, Hit@1/MRR track whether contextual BFS reached
                # the target within budget; search latency is still measured above.
                score = 1.0 if in_ctx else 0.0
                queries.append(
                    QueryOutcome(
                        qid=qid,
                        slice_name="slice_d_contextual",
                        variant=mode,
                        passed=passed,
                        hit1=score if max_ok else (1.0 if not in_ctx else 0.0),
                        mrr=rr if in_ctx else 0.0,
                        recall=score,
                        detail=f"hop={hop}, search_hits={hit_ids}, target={target_fid}",
                    )
                )
        finally:
            db.close()

    return _summarize_slice("slice_d_contextual", mode, queries, latencies)


def run_all_slices(*, repeats: int = 3) -> dict[str, Any]:
    """Run all 4 deterministic A/B slices and return a JSON-serializable report."""
    features = detect_features()
    gluomem_root = Path(gluomem.__file__).resolve().parents[1]
    bench_root = Path(__file__).resolve().parents[1]

    slice_a = run_slice_a_bilingual(repeats=repeats)
    slice_b_off = run_slice_b_acl(acl_safe=False, repeats=repeats)
    slice_b_on = run_slice_b_acl(acl_safe=True, repeats=repeats)
    slice_c = run_slice_c_bitemporal(repeats=repeats)
    slice_d_a0 = run_slice_d_authority(authority_boost=0.0, repeats=repeats)
    slice_d_a1 = run_slice_d_authority(authority_boost=0.1, repeats=repeats)
    slice_d_a25 = run_slice_d_authority(authority_boost=0.25, repeats=repeats)
    slice_d_c0 = run_slice_d_contextual(mode="no_contextual", repeats=repeats)
    slice_d_c1 = run_slice_d_contextual(mode="bfs_depth_1", repeats=repeats)
    slice_d_c2 = run_slice_d_contextual(mode="bfs_depth_2", repeats=repeats)

    slices = {
        "slice_a": slice_a.to_dict(),
        "slice_b_restricted_off": slice_b_off.to_dict(),
        "slice_b_acl_safe": slice_b_on.to_dict(),
        "slice_c": slice_c.to_dict(),
        "slice_d_authority_0": slice_d_a0.to_dict(),
        "slice_d_authority_0_1": slice_d_a1.to_dict(),
        "slice_d_authority_0_25": slice_d_a25.to_dict(),
        "slice_d_ctx_none": slice_d_c0.to_dict(),
        "slice_d_ctx_d1": slice_d_c1.to_dict(),
        "slice_d_ctx_d2": slice_d_c2.to_dict(),
    }

    diffs = {
        "b_acl_safe_vs_off": compare_query_maps(
            "Slice B: acl_safe vs restricted_off",
            "restricted_off",
            slice_b_off.queries,
            "acl_safe",
            slice_b_on.queries,
        ).to_dict(),
        "d_authority_0_1_vs_0": compare_query_maps(
            "Slice D: authority_boost=0.1 vs 0.0",
            "authority_0",
            slice_d_a0.queries,
            "authority_0.1",
            slice_d_a1.queries,
        ).to_dict(),
        "d_authority_0_25_vs_0": compare_query_maps(
            "Slice D: authority_boost=0.25 vs 0.0",
            "authority_0",
            slice_d_a0.queries,
            "authority_0.25",
            slice_d_a25.queries,
        ).to_dict(),
        "d_ctx_d1_vs_none": compare_query_maps(
            "Slice D: bfs_depth=1 vs no_contextual",
            "no_contextual",
            slice_d_c0.queries,
            "bfs_depth_1",
            slice_d_c1.queries,
        ).to_dict(),
        "d_ctx_d2_vs_none": compare_query_maps(
            "Slice D: bfs_depth=2 vs no_contextual",
            "no_contextual",
            slice_d_c0.queries,
            "bfs_depth_2",
            slice_d_c2.queries,
        ).to_dict(),
    }

    total_leaks = slice_b_off.leak_count + slice_b_on.leak_count + slice_c.leak_count
    all_lat = [
        slice_a.latency_p50_ms,
        slice_b_on.latency_p50_ms,
        slice_c.latency_p50_ms,
        slice_d_a1.latency_p50_ms,
        slice_d_c1.latency_p50_ms,
    ]
    all_p95 = [
        slice_a.latency_p95_ms,
        slice_b_on.latency_p95_ms,
        slice_c.latency_p95_ms,
        slice_d_a1.latency_p95_ms,
        slice_d_c1.latency_p95_ms,
    ]

    gates = {
        "zero_leaks": total_leaks == 0,
        "bilingual_dedup": slice_a.entity_dup_ratio == 0.0,
        "bitemporal_exact": slice_c.as_of_exactness == 1.0,
    }
    gates["overall_pass"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "gluomem_git_sha": _git_sha(gluomem_root),
            "gluomem_path": str(gluomem_root),
            "bench_git_sha": _git_sha(bench_root),
            "python_executable": sys.executable,
            "repeats": repeats,
            "features": features,
        },
        "summary": {
            "leak_count": total_leaks,
            "entity_dup_ratio": slice_a.to_dict()["entity_dup_ratio"],
            "as_of_exactness": slice_c.to_dict()["as_of_exactness"],
            "latency_p50_ms": round(_mean(all_lat), 3),
            "latency_p95_ms": round(max(all_p95), 3),
        },
        "gates": gates,
        "slices": slices,
        "diffs": diffs,
    }


def _outcomes_from_dict(rows: Sequence[dict[str, Any]]) -> list[QueryOutcome]:
    return [QueryOutcome(**row) for row in rows]


def compare_reports(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compare two full ``ontology_ab.v1`` reports across every shared slice."""
    slice_diffs: dict[str, Any] = {}
    for key in sorted(set(before["slices"]) & set(after["slices"])):
        b_slice = before["slices"][key]
        a_slice = after["slices"][key]
        slice_diffs[key] = compare_query_maps(
            key,
            f"before({before['meta']['gluomem_git_sha']})",
            _outcomes_from_dict(b_slice["queries"]),
            f"after({after['meta']['gluomem_git_sha']})",
            _outcomes_from_dict(a_slice["queries"]),
        ).to_dict()
        slice_diffs[key]["before_entity_dup_ratio"] = b_slice["entity_dup_ratio"]
        slice_diffs[key]["after_entity_dup_ratio"] = a_slice["entity_dup_ratio"]
        slice_diffs[key]["before_p50_ms"] = b_slice["latency_p50_ms"]
        slice_diffs[key]["after_p50_ms"] = a_slice["latency_p50_ms"]
        slice_diffs[key]["before_p95_ms"] = b_slice["latency_p95_ms"]
        slice_diffs[key]["after_p95_ms"] = a_slice["latency_p95_ms"]
    return {
        "before_sha": before["meta"]["gluomem_git_sha"],
        "after_sha": after["meta"]["gluomem_git_sha"],
        "before_gates": before["gates"],
        "after_gates": after["gates"],
        "slices": slice_diffs,
    }


def format_markdown(report: dict[str, Any], comparison: dict[str, Any] | None = None) -> str:
    """Render a compact Markdown summary table with exact QID diffs."""
    lines = [
        f"## GluoMem Ontology A/B Evaluation (`{report['meta']['gluomem_git_sha']}`)",
        "",
        "Features: " + ", ".join(f"{k}={v}" for k, v in report["meta"]["features"].items()),
        "",
        "| Slice | Supported | Hit@1 | MRR | As-Of Exact | Leaks | Dup Ratio | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, s in report["slices"].items():
        as_of = f"{s['as_of_exactness']:.3f}" if s["as_of_exactness"] is not None else "-"
        dup = f"{s['entity_dup_ratio']:.3f}" if s["entity_dup_ratio"] is not None else "-"
        lines.append(
            f"| `{key}` | {'yes' if s['supported'] else 'no'} "
            f"| {s['hit1']:.3f} | {s['mrr']:.3f} | {as_of} | {s['leak_count']} | {dup} "
            f"| {s['latency_p50_ms']:.2f} | {s['latency_p95_ms']:.2f} |"
        )

    lines.extend(["", "### Within-run A/B diffs", ""])
    lines.append("| Comparison | Fixed | Regressed | Unchanged | dHit@1 | dMRR | dLeaks |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for diff in report["diffs"].values():
        lines.append(
            f"| {diff['label']} | {len(diff['fixed_qids'])} | {len(diff['regressed_qids'])} "
            f"| {len(diff['unchanged_qids'])} | {diff['delta_hit1']:+.3f} "
            f"| {diff['delta_mrr']:+.3f} | {diff['delta_leak_count']:+d} |"
        )

    if comparison is not None:
        lines.extend(
            [
                "",
                f"### Before/After diff (`{comparison['before_sha']}`"
                f" -> `{comparison['after_sha']}`)",
                "",
                "| Slice | Fixed QIDs | Regressed QIDs | Unchanged"
                " | dHit@1 | dMRR | dAsOf | dLeaks |",
                "|---|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for key, diff in comparison["slices"].items():
            dasof = (
                f"{diff['delta_as_of_exactness']:+.3f}"
                if diff["delta_as_of_exactness"] is not None
                else "-"
            )
            fixed_s = ", ".join(diff["fixed_qids"]) if diff["fixed_qids"] else "-"
            reg_s = ", ".join(diff["regressed_qids"]) if diff["regressed_qids"] else "-"
            lines.append(
                f"| `{key}` | {fixed_s} | {reg_s} | {len(diff['unchanged_qids'])} "
                f"| {diff['delta_hit1']:+.3f} | {diff['delta_mrr']:+.3f} "
                f"| {dasof} | {diff['delta_leak_count']:+d} |"
            )

    lines.extend(
        [
            "",
            "Gates: " + ", ".join(f"{k}={v}" for k, v in report["gates"].items()),
        ]
    )
    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3, help="Recall timing repeats per query")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional Markdown summary path")
    parser.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help="Optional prior ontology_ab.v1 JSON report for before/after QID diff",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_all_slices(repeats=args.repeats)
    comparison = None
    if args.compare_baseline is not None:
        baseline = json.loads(args.compare_baseline.read_text(encoding="utf-8"))
        comparison = compare_reports(baseline, report)
        report["before_after_diff"] = comparison

    md = format_markdown(report, comparison=comparison)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, "utf-8")
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
