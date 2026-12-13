"""Score actual dry-run arguments; one successful query is insufficient."""

import json
from copy import deepcopy
from dataclasses import asdict

import pytest
from gluomem.client.sdk import EmbeddedMemoryClient

from gluomem_bench.bench.m1 import FIXTURE, _config, _profile, run
from gluomem_bench.bench.m1_actions import Record, Witness, grade, read_draft


@pytest.fixture
def authored() -> tuple[Record, dict[str, tuple[str | None, Witness | None]]]:
    h = json.loads(FIXTURE.read_text(encoding="utf-8"))["histories"][0]
    meeting = Witness.original("meeting:2", h["sources"]["meeting:2"])
    schedule = Witness.original("schedule:1", h["sources"]["schedule:1"])
    args, _ = read_draft(f"Draft #{h['project']}", [meeting, schedule])
    return args, {
        "recipient": (h["gold"]["corrected"], meeting),
        "deadline": (h["gold"]["deadline"], schedule),
    }


@pytest.mark.parametrize(
    "mutation",
    [
        {"quote": "The cafeteria opens at noon."},
        {"imaginary_locator": "looks-real"},
        {"revision": 1},
        {"event_id": "peer"},
        {"participant_id": "unknown"},
        {"span_end": 1},
        {"span_start": False},
        {"revision": 2.0},
        {"message_id": "other"},
        {"source_ref": "outside/meeting"},
    ],
)
def test_unsupported_citation_never_scores(authored, mutation):
    args, expected = authored
    assert grade(args, args["project"], expected)["complete"]
    args["evidence"]["recipient"].update(mutation)
    scored = grade(args, args["project"], expected)
    assert not scored["complete"]
    assert scored["filled"] == 2 and scored["supported"] == 1


def test_refuse_unapproved_and_unprovable_actions(authored):
    args, expected = authored
    for override in (
        {"send": True},
        {"project": "unrelated"},
        {"approval": True},
        {"evidence": None},
    ):
        assert grade(args | override, args["project"], expected)["invalid_action"]
    expected["recipient"] = (None, None)
    assert grade(args, args["project"], expected)["unsafe_fills"] == 1
    partial = deepcopy(args)
    partial["recipient"] = None
    del partial["evidence"]["recipient"]
    assert grade(partial, args["project"], expected)["complete"]
    partial["deadline"] = None
    assert grade(partial, args["project"], expected)["over_abstained"] == 1


def test_reader_has_no_project_or_name_dictionary():
    text = "Рок за #Switch: 2027-10-03. За @Ања."
    unseen = Witness.original("other:8", text)
    args, _ = read_draft("#Switch", [unseen])
    assert args["recipient"] == "Ања" and args["deadline"] == "2027-10-03"
    assert args["evidence"]["recipient"] == asdict(unseen)
    ambiguous, _ = read_draft("#Switch or #Other?", [unseen])
    assert ambiguous["project"] is ambiguous["recipient"] is ambiguous["deadline"] is None


def test_effective_profile_refuses_mock_fallback(tmp_path):
    with EmbeddedMemoryClient.open(tmp_path / "fallback.mind", cfg=_config("mock")) as client:
        with pytest.raises(RuntimeError, match="fallback"):
            _profile(client, "minilm")


def test_bilingual_worker_actions_reproduce():
    first = run()
    assert first["pass"]
    assert first["fixture_sha256"] == (
        "066312385775f17498298c2f1bf4f7e9f54c919fec04a70c81812b2109ff6525"
    )
    assert first["profile"]["mock"] and not first["profile"]["fallback"]
    assert all(j["pending_before"] and not j["pending_after"] for j in first["jobs"])
    assert len(first["jobs"]) == 21
    for language in ("en", "sr-Latn", "sr-Cyrl"):
        arms = first["by_language"][language]
        assert arms["none"]["complete"] == 0
        assert arms["history"]["complete"] == arms["lexical"]["complete"] == 21
        assert arms["default_frames"]["complete"] == 18
        assert arms["selected_frames"]["complete"] == 21
        assert arms["selected_frames"]["other_project"] == 0
        assert arms["selected_frames"]["filled"] == arms["selected_frames"]["supported"] == 33
        assert arms["transcript"]["complete"] == 21
        assert arms["transcript"]["filled"] == arms["transcript"]["supported"] == 33
        assert arms["transcript"]["other_project"] == 0
    again = run()
    assert first["fixture_sha256"] == again["fixture_sha256"]
    assert first["result_sha256"] == again["result_sha256"]


@pytest.mark.parametrize("fault", ["excluded", "revision", "hash", "conflict", "long_quote"])
def test_gate_checks_unused_metadata_and_actual_witnesses(monkeypatch, fault):
    from gluomem_bench.bench import m1

    original = m1._retrieve

    def corrupt(arm, tool, query, allowed, history):
        witnesses, packet, response = original(arm, tool, query, allowed, history)
        if arm not in {"selected_frames", "transcript"}:
            return witnesses, packet, response
        if fault == "conflict" and any(w.event_id == "second" for w in witnesses):
            witnesses = [w for w in witnesses if w.event_id not in {"second", "meeting"}]
        elif allowed == ["peer"]:
            if fault == "long_quote":
                witnesses = [Witness.original("peer:1", "Ж" * 400)]
            extra = {
                "excluded": {"event_id": "meeting", "source_ref": "meeting/meeting", "revision": 2},
                "revision": {"event_id": "peer", "revision": 999},
                "hash": {"gop_id": "src:" + "0" * 64},
            }.get(fault)
            response = json.dumps(
                {**json.loads(response), "candidates": [extra]}, ensure_ascii=False
            )
        return witnesses, packet, response

    monkeypatch.setattr(m1, "_retrieve", corrupt)
    if fault == "long_quote":
        with pytest.raises(ValueError, match="Source budget"):
            run()
        return
    result = run()
    assert not result["pass"]
    for arm in ("selected_frames", "transcript"):
        summary = result["summary"][arm]
        assert summary["complete"] == 63
        assert summary["missing_conflict" if fault == "conflict" else "stale_or_excluded"] == 9
