"""Tests for the zero-LLM deterministic 4-slice ontology A/B evaluation runner."""

from __future__ import annotations

import json
from pathlib import Path

from gluomem_bench.ontology_ab import (
    QueryOutcome,
    compare_query_maps,
    compare_reports,
    format_markdown,
    run_all_slices,
    run_slice_a_bilingual,
    run_slice_b_acl,
    run_slice_c_bitemporal,
    run_slice_d_authority,
    run_slice_d_contextual,
)


def test_compare_query_maps_exact_qid_buckets():
    base = [
        QueryOutcome("q1", "s", "b", False, 0.0, 0.0),
        QueryOutcome("q2", "s", "b", True, 1.0, 1.0),
        QueryOutcome("q3", "s", "b", True, 1.0, 1.0),
        QueryOutcome("q4", "s", "b", False, 0.0, 0.0, leaked=True),
    ]
    cand = [
        QueryOutcome("q1", "s", "c", True, 1.0, 1.0),
        QueryOutcome("q2", "s", "c", False, 0.0, 0.5),
        QueryOutcome("q3", "s", "c", True, 1.0, 1.0),
        QueryOutcome("q4", "s", "c", True, 1.0, 1.0, leaked=False),
    ]
    diff = compare_query_maps("test", "b", base, "c", cand)
    assert diff.fixed_qids == ["q1", "q4"]
    assert diff.regressed_qids == ["q2"]
    assert diff.unchanged_qids == ["q3"]
    assert diff.delta_hit1 == 0.25
    assert diff.delta_mrr == 0.375
    assert diff.delta_leak_count == -1


def test_slice_b_acl_zero_leaks():
    rep_off = run_slice_b_acl(acl_safe=False, repeats=1)
    rep_on = run_slice_b_acl(acl_safe=True, repeats=1)
    assert rep_off.leak_count == 0
    assert rep_on.leak_count == 0
    assert all(not q.leaked for q in rep_off.queries)
    assert all(not q.leaked for q in rep_on.queries)
    assert any(q.qid == "B:leak:cross_owner" and q.passed for q in rep_on.queries)
    assert any(q.qid == "B:leak:cross_tenant" and q.passed for q in rep_on.queries)
    assert any(q.qid == "B:leak:ungranted_event" and q.passed for q in rep_on.queries)


def test_slice_c_gdpr_forget_always_erases():
    rep = run_slice_c_bitemporal(repeats=1)
    assert rep.leak_count == 0
    gdpr = next(q for q in rep.queries if q.qid == "C:gdpr_forget:erased_from_as_of_and_sql")
    assert gdpr.passed is True
    assert gdpr.leaked is False
    assert gdpr.as_of_exact == 1.0


def test_slice_a_and_slice_d_structure():
    rep_a = run_slice_a_bilingual(repeats=1)
    assert rep_a.entity_dup_ratio is not None
    assert rep_a.entity_dup_ratio >= 0.0
    assert len(rep_a.queries) == 15

    rep_da0 = run_slice_d_authority(authority_boost=0.0, repeats=1)
    rep_da1 = run_slice_d_authority(authority_boost=0.1, repeats=1)
    assert len(rep_da0.queries) == 3
    assert len(rep_da1.queries) == 3

    rep_dc0 = run_slice_d_contextual(mode="no_contextual", repeats=1)
    rep_dc1 = run_slice_d_contextual(mode="bfs_depth_1", repeats=1)
    rep_dc2 = run_slice_d_contextual(mode="bfs_depth_2", repeats=1)
    # Contextual BFS expands monotonically with bfs_depth and respects depth cap.
    assert any(q.qid == "D:ctx:hop0_direct" and not q.passed for q in rep_dc0.queries)
    assert any(q.qid == "D:ctx:hop0_direct" and q.passed for q in rep_dc1.queries)
    assert any(q.qid == "D:ctx:hop1_neighbor" and q.passed for q in rep_dc1.queries)
    assert any(q.qid == "D:ctx:hop2_bridge" and not q.passed for q in rep_dc1.queries)
    assert any(q.qid == "D:ctx:hop2_bridge" and q.passed for q in rep_dc2.queries)
    assert any(q.qid == "D:ctx:hop3_beyond_d2" and q.passed for q in rep_dc2.queries)


def test_run_all_slices_and_roundtrip_comparison(tmp_path: Path):
    report = run_all_slices(repeats=1)
    assert report["schema_version"] == "ontology_ab.v1"
    assert report["summary"]["leak_count"] == 0
    assert set(report["slices"]) == {
        "slice_a",
        "slice_b_restricted_off",
        "slice_b_acl_safe",
        "slice_c",
        "slice_d_authority_0",
        "slice_d_authority_0_1",
        "slice_d_authority_0_25",
        "slice_d_ctx_none",
        "slice_d_ctx_d1",
        "slice_d_ctx_d2",
    }
    json_path = tmp_path / "report.json"
    json_path.write_text(json.dumps(report), encoding="utf-8")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    comp = compare_reports(loaded, loaded)
    assert all(len(d["fixed_qids"]) == 0 for d in comp["slices"].values())
    assert all(len(d["regressed_qids"]) == 0 for d in comp["slices"].values())
    md = format_markdown(loaded, comparison=comp)
    assert "GluoMem Ontology A/B Evaluation" in md
    assert "Before/After diff" in md
