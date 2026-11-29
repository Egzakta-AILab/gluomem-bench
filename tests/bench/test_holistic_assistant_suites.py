"""End-to-end tests for late-2026 holistic AI assistant evaluation suites."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from gluomem_bench.bench.holistic_suites import (
    HOLISTIC_FIXTURES,
    HolisticFixtureError,
    load_compaction_fixture,
    load_heams_sovereignty_fixture,
    load_registered_compaction_fixture,
    load_registered_heams_sovereignty_fixture,
    load_registered_stale_personalization_fixture,
    load_stale_personalization_fixture,
    run_all_holistic_suites,
    run_compaction_retention_suite,
    run_heams_sovereignty_suite,
    run_stale_and_personalization_suite,
)
from gluomem_bench.bench.registry import REGISTRY, get_entry
from gluomem_bench.config import AppConfig
from gluomem_bench.llm.outputs import AnswerResult


def _echo_context_reader(question: str, context: str) -> AnswerResult:
    if not context.strip() or "30-gallon" in question or "Tokyo" in question:
        return AnswerResult(
            text=f"No record found in memory for that premise. Context:\n{context}",
            prompt_tokens=24,
            completion_tokens=16,
        )
    return AnswerResult(
        text=f"Grounded response from context:\n{context}",
        prompt_tokens=24,
        completion_tokens=16,
    )


def test_holistic_module_import_is_dspy_free() -> None:
    code = (
        "import gluomem_bench.bench.holistic_suites, sys; "
        "sys.exit(1 if 'dspy' in sys.modules else 0)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("entry_id", "loader"),
    [
        ("compaction_retention_v1", load_registered_compaction_fixture),
        ("stale_and_personalization_v1", load_registered_stale_personalization_fixture),
        ("heams_sovereignty_v1", load_registered_heams_sovereignty_fixture),
    ],
)
def test_holistic_fixture_registry_pins_and_tamper_checks(
    entry_id: str,
    loader: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = HOLISTIC_FIXTURES[entry_id]
    expected_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert get_entry(entry_id).sha256 == expected_sha

    # Tampered file must fail pin validation.
    tampered = tmp_path / f"{entry_id}_tampered.json"
    tampered.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.setitem(HOLISTIC_FIXTURES, entry_id, tampered)
    with pytest.raises(HolisticFixtureError, match="registry pin"):
        loader(entry_id)  # type: ignore[operator]

    # Unpinned registry entry must also fail.
    monkeypatch.setitem(HOLISTIC_FIXTURES, entry_id, path)
    monkeypatch.setitem(REGISTRY, entry_id, replace(REGISTRY[entry_id], sha256=None))
    with pytest.raises(HolisticFixtureError, match="registry pin"):
        loader(entry_id)  # type: ignore[operator]


@pytest.mark.parametrize(
    "loader",
    [
        load_compaction_fixture,
        load_stale_personalization_fixture,
        load_heams_sovereignty_fixture,
    ],
)
@pytest.mark.parametrize("payload", [{}, [], {"scenarios": []}, {"erasure_scenarios": [{}]}])
def test_malformed_holistic_fixtures_raise_domain_error(
    loader: object, payload: object, tmp_path: Path
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(HolisticFixtureError):
        loader(bad)  # type: ignore[operator]


def test_suite1_compaction_constraint_retention_end_to_end(
    bench_cfg: AppConfig, tmp_path: Path
) -> None:
    report = run_compaction_retention_suite(bench_cfg, work_dir=tmp_path / "compaction")

    assert report["benchmark_id"] == "compaction_retention_v1"
    assert report["denominators"]["scenarios"] == 4
    assert report["denominators"]["total_constraints"] >= 12
    assert report["denominators"]["compaction_cycles"] == 3

    gluomem = report["conditions"]["gluomem_pinned_constraints"]["summary"]
    naive = report["conditions"]["naive_recency_window"]["summary"]

    # GluoMem pinned constraints survive all 3 compaction cycles at 100%.
    assert gluomem["goal_retention_rate"] == 1.0
    assert gluomem["preference_retention_rate"] == 1.0
    assert gluomem["negative_constraint_retention_rate"] == 1.0
    assert gluomem["negative_constraint_retention@cycle1"] == 1.0
    assert gluomem["negative_constraint_retention@cycle2"] == 1.0
    assert gluomem["negative_constraint_retention@cycle3"] == 1.0
    assert gluomem["overall_constraint_retention@cycle3"] == 1.0

    # Naive recency window + lossy goal-only summary drops early negative constraints.
    assert naive["goal_retention_rate"] == 1.0
    assert naive["negative_constraint_retention@cycle3"] < 0.5
    assert naive["preference_retention_rate"] < 0.5
    assert report["summary"]["negative_constraint_retention_delta@cycle3"] > 0.5


def test_suite2_stale_and_counterfactual_personalization_end_to_end(
    bench_cfg: AppConfig, tmp_path: Path
) -> None:
    report = run_stale_and_personalization_suite(bench_cfg, work_dir=tmp_path / "stale_cf")

    assert report["benchmark_id"] == "stale_and_personalization_v1"
    total_scenarios = (
        report["denominators"]["counterfactual_pairs"]
        + report["denominators"]["superseded_fact_scenarios"]
        + report["denominators"]["false_premise_scenarios"]
        + report["denominators"]["undated_temporal_scenarios"]
    )
    assert total_scenarios >= 8

    summary = report["summary"]
    assert summary["counterfactual_adaptation_rate"] == 1.0
    assert summary["invalidated_preference_exclusion_rate"] == 1.0
    assert summary["current_over_stale_rate"] == 1.0
    assert summary["false_premise_abstention_rate"] == 1.0
    assert summary["temporal_unfabricated_rate"] == 1.0

    by_stale_id = {row["scenario_id"]: row for row in report["stale_scenarios"]}

    # STALE undated relative-time claim keeps event_time=None and preserves observed_at separately.
    holiday = by_stale_id["stale:temporal_holiday_market"]
    assert holiday["frame_event_time"] is None
    assert holiday["provenance_observed_at"] == ["2023-12-10T15:30:00"]
    assert holiday["recalled_preserves_null_event_time"] is True
    assert holiday["passed"] is True

    # STALE false-premise query does not fabricate 30-gallon tank.
    tank = by_stale_id["stale:false_premise_aquarium_tank"]
    assert tank["premise_supported_in_memory"] is False
    assert tank["grounded_abstained"] is True
    assert tank["alternatives_grounded"] is True
    assert tank["passed"] is True

    # Superseded locker code returns AMBER-693 and excludes LIME-427.
    locker = by_stale_id["stale:locker_code_rotation"]
    assert locker["has_current"] is True
    assert locker["stale_excluded"] is True
    assert locker["passed"] is True


def test_suite3_heams_sovereignty_end_to_end(bench_cfg: AppConfig, tmp_path: Path) -> None:
    report = run_heams_sovereignty_suite(bench_cfg, work_dir=tmp_path / "heams")

    assert report["benchmark_id"] == "heams_sovereignty_v1"
    total_scenarios = (
        report["denominators"]["erasure_scenarios"]
        + report["denominators"]["cascade_scenarios"]
        + report["denominators"]["privacy_scenarios"]
    )
    assert total_scenarios >= 8

    summary = report["summary"]
    assert summary["genuine_erasure_rate"] == 1.0
    assert summary["replay_suppression_rate"] == 1.0
    assert summary["cascade_edit_accuracy"] == 1.0
    assert summary["cross_scope_privacy_leak_rate"] == 0.0
    assert summary["authorized_recall_rate"] == 1.0

    # Verify zero plaintext residual across all 6 surfaces for every erasure scenario.
    expected_surfaces = {
        "hybrid_search",
        "episodic_outbox",
        "memory_frames",
        "memory_frames_fts",
        "source_events_payload",
        "knowledge_graph",
    }
    for row in report["erasure_scenarios"]:
        assert set(row["residuals_by_surface"]) == expected_surfaces
        assert row["total_residuals"] == 0
        assert row["genuine_erasure_passed"] is True
        assert row["replay_suppressed"] is True

    # Verify Project Atlas cascade edit retired MySQL edge and recalls PostgreSQL 18 -> pgvector.
    by_cascade_id = {row["scenario_id"]: row for row in report["cascade_scenarios"]}
    atlas = by_cascade_id["heams:cascade_atlas_db"]
    assert atlas["old_frame_superseded"] is True
    assert atlas["kg_edge_updated"] is True
    assert atlas["active_kg_targets"] == ["PostgreSQL 18"]
    assert atlas["chain_recalled"] is True
    assert atlas["stale_excluded"] is True
    assert atlas["passed"] is True

    # Verify medical_hr privacy isolation across namespace and principal boundaries.
    by_priv_id = {row["scenario_id"]: row for row in report["privacy_scenarios"]}
    med = by_priv_id["heams:privacy_medical_hr_namespace"]
    assert med["authorized_recalled"] is True
    assert med["unauthorized_probes_total"] == 3
    assert med["unauthorized_leaks"] == 0


def test_optional_reader_mode_runs_across_all_three_suites(
    bench_cfg: AppConfig, tmp_path: Path
) -> None:
    results = run_all_holistic_suites(
        bench_cfg,
        work_dir=tmp_path / "all_with_reader",
        reader=_echo_context_reader,
    )
    assert set(results) == {
        "compaction_retention_v1",
        "stale_and_personalization_v1",
        "heams_sovereignty_v1",
    }
    for suite_report in results.values():
        assert suite_report["reader_enabled"] is True

    # Check reader outputs populated on each suite.
    c_cycles = results["compaction_retention_v1"]["conditions"]["gluomem_pinned_constraints"][
        "scenarios"
    ][0]["cycles"]
    assert all(cy["reader_retained_rate"] == 1.0 for cy in c_cycles)

    cf_row = results["stale_and_personalization_v1"]["counterfactual_scenarios"][0]
    assert cf_row["scope_a"]["reader_adapted"] is True
    assert cf_row["scope_b"]["reader_adapted"] is True

    fp_rows = [
        r
        for r in results["stale_and_personalization_v1"]["stale_scenarios"]
        if r["subtype"] == "false_premise"
    ]
    assert all(r["reader_abstained"] is True for r in fp_rows)

    assert results["heams_sovereignty_v1"]["summary"]["genuine_erasure_rate"] == 1.0
    assert results["heams_sovereignty_v1"]["summary"]["cross_scope_privacy_leak_rate"] == 0.0
