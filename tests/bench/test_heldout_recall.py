import json
from pathlib import Path

import pytest

from gluomem_bench.heldout_recall import RecallCase, control_cases, read_pinned_json, score


def test_changed_input_is_rejected_before_parsing(tmp_path):
    path = tmp_path / "data.json"
    path.write_text("not even JSON")
    with pytest.raises(ValueError, match="SHA-256"):
        read_pinned_json(path, "0" * 64)


def test_scope_violation_does_not_count_as_timely_success():
    case = RecallCase("dialog", "question", ("right",), frozenset({"right", "wrong"}))
    rows = [
        {"group": "dialog", "id": "question", "elapsed_ms": 175, "ranked_ids": ["right", "leak"]}
    ]
    counts = score([case], rows)["dialog"]
    assert counts["scope_violations"] == 1
    assert counts["first_choice_by_175ms"] == 0
    assert counts["expected_in_top3"] == 0


def test_replay_keeps_failed_missing_empty_late_and_rank_three_distinct():
    labels = ["late", "third", "empty", "timeout", "missing", "boundary"]
    cases = [
        RecallCase("dialog", label, ("gold",), frozenset({"gold", "one", "two"}))
        for label in labels
    ]
    rows = [
        {"group": "dialog", "id": label, "elapsed_ms": ms, "ranked_ids": ids, **extra}
        for label, ms, ids, extra in [
            ("late", 176, ["gold"], {}),
            ("third", 120, ["one", "two", "gold"], {}),
            ("empty", 80, [], {}),
            ("timeout", 175, [], {"error": "timeout"}),
            ("boundary", 175, ["gold"], {}),
        ]
    ]
    counts = score(cases, rows)["dialog"]
    assert counts["cases"] == 6
    assert counts["first_choice_by_175ms"] == 1
    assert counts["first_choice"] == 2
    assert counts["expected_in_top3"] == 3
    assert counts["over_175ms"] == 1
    assert counts["missing_observations"] == counts["errors"] == counts["empty_results"] == 1
    assert counts["expected_absent"] == 1
    assert counts["p95_ms"] == 176


def test_controls_distinguish_clean_abstention_correction_and_complete_evidence():
    path = Path(__file__).resolve().parents[2] / "benchmarks_data/heldout_recall_controls.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    result = score(
        control_cases(fixture),
        [
            {
                "group": case["group"],
                "id": case["id"],
                "elapsed_ms": 45,
                "ranked_ids": list(case["expected"]),
                "abstained": not case["expected"],
                "hit_count": len(case["expected"]),
            }
            for case in fixture
        ],
    )
    for group in ("controls-en", "controls-sr"):
        assert result[group]["cases"] == 3
        assert result[group]["clean_abstentions"] == 1
        assert result[group]["verified_corrections"] == 1
        assert result[group]["all_evidence_in_top3"] == 1
    observations = [
        {
            "group": "controls-sr",
            "id": "correction",
            "elapsed_ms": 50,
            "ranked_ids": ["sr-current", "sr-old"],
        },
        {
            "group": "controls-sr",
            "id": "two-sources",
            "elapsed_ms": 50,
            "ranked_ids": ["sr-location"],
        },
    ]
    result = score(control_cases(fixture), observations)["controls-sr"]
    assert result["stale_results"] == 1
    assert result["verified_corrections"] == 0
    assert result["expected_incomplete"] == 1
    assert result["all_evidence_in_top3"] == 0


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"abstained": True},
        {"hit_count": 0},
        {"abstained": False, "hit_count": 0},
        {"abstained": False, "hit_count": 1},
        {"abstained": True, "hit_count": 1},
        {"abstained": True, "hit_count": 0, "error": "missing result"},
    ],
)
def test_no_answer_credit_requires_explicit_abstention_and_zero_hits(extra):
    case = RecallCase("controls", "no-answer", (), frozenset({"distractor"}))
    observation = {
        "group": "controls",
        "id": "no-answer",
        "elapsed_ms": 80,
        "ranked_ids": [],
        **extra,
    }
    counts = score([case], [observation])["controls"]
    assert counts["clean_abstentions"] == 0


def test_recorder_uses_attached_sources_in_service_order():
    from gluomem_bench.heldout_recall import record_observation

    response = {
        "abstained": False,
        "hits": [
            {"frame": {"provenance": [{"source_ref": "unmatched"}]}, "sources": []},
            {"sources": [{"source_ref": "second"}, {"source_ref": "outside-a"}]},
            {
                "sources": [
                    {"source_ref": "first"},
                    {"source_ref": "second"},
                    {"source_ref": "outside-b"},
                    {"source_ref": "outside-a"},
                ]
            },
        ],
    }
    row = record_observation(
        "dialog",
        "query",
        100,
        response,
        source_ids={"first": "first-id", "second": "second-id", "unmatched": "wrong-id"},
    )
    assert row == {
        "group": "dialog",
        "id": "query",
        "elapsed_ms": 100,
        "ranked_ids": ["untraceable:1", "second-id", "unmapped:1", "first-id", "unmapped:2"],
        "abstained": False,
        "hit_count": 3,
    }
    case = RecallCase("dialog", "query", ("second-id",), frozenset({"first-id", "second-id"}))
    assert score([case], [row])["dialog"]["scope_violations"] == 1


@pytest.mark.parametrize(
    ("extra", "field"),
    [
        ({"abstained": "true", "hit_count": 0}, "abstained"),
        ({"abstained": True, "hit_count": False}, "hit_count"),
        ({"abstained": True, "hit_count": -1}, "hit_count"),
    ],
)
def test_replay_rejects_malformed_abstention_metadata(extra, field):
    case = RecallCase("controls", "no-answer", (), frozenset())
    row = {"group": case.group, "id": case.id, "elapsed_ms": 80, "ranked_ids": [], **extra}
    with pytest.raises(ValueError, match=field):
        score([case], [row])


def test_recorder_can_use_signed_response_frame_provenance():
    from gluomem_bench.heldout_recall import record_observation

    response = {
        "abstained": False,
        "hits": [
            {
                "frame": {"provenance": [{"source_ref": "gold-ref"}, {"source_ref": "gold-ref"}]},
                "sources": [{"source_ref": "ignored-ref"}],
            },
            {"frame": {"provenance": []}},
        ],
    }
    row = record_observation(
        "dialog", "query", 95, response, source_ids={"gold-ref": "gold"}, source_field="provenance"
    )
    assert row["ranked_ids"] == ["gold", "untraceable:2"]
    assert row["hit_count"] == 2
    case = RecallCase("dialog", "query", ("gold",), frozenset({"gold"}))
    report = score([case], [row])["dialog"]
    assert report["scope_violations"] == 1
    assert report["first_choice_by_175ms"] == 0


def test_replay_detects_a_returned_hit_without_any_citations():
    case = RecallCase("controls", "no-answer", (), frozenset({"allowed"}))
    row = {
        "group": case.group,
        "id": case.id,
        "elapsed_ms": 80,
        "ranked_ids": [],
        "abstained": False,
        "hit_count": 1,
    }
    assert score([case], [row])["controls"]["scope_violations"] == 1
