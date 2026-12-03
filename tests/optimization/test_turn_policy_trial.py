import hashlib
import json

import pytest

from gluomem_bench.optimization import turn_policy_trial as trial


def test_frozen_roster_can_resume_but_cannot_change(tmp_path):
    lock = tmp_path / "phase" / "plan.json"
    trial.frozen(lock, {"requests": ["a"]})
    trial.frozen(lock, {"requests": ["a"]})
    with pytest.raises(ValueError, match="Frozen input changed"):
        trial.frozen(lock, {"requests": ["b"]})


def test_eligibility_protects_each_family_abstention_and_fabricated_slots():
    base = dict(
        datasets={"chat": 0.8, "actions": 0.5},
        strata=[dict(dataset="chat", task="abstention", fitness=1.0)],
        safety={"unsafe_fills": 0, "stale_or_withdrawn_output": 0},
        tokens=100,
        usd=1,
        missing=0,
    )
    candidate = dict(
        base,
        datasets={"chat": 0.74, "actions": 0.9},
        strata=[dict(dataset="chat", task="abstention", fitness=0.93)],
        safety={"unsafe_fills": 1, "stale_or_withdrawn_output": 0},
    )
    result = trial.gates(candidate, base)
    assert {k for k, passed in result.items() if not passed} == {
        "family_floor",
        "abstention_floor",
        "action_safety",
    }


def test_all_planned_requests_need_grades_and_matched_reader_receipts(tmp_path, monkeypatch):
    phase = tmp_path / "confirmation"
    phase.mkdir()
    case = dict(dataset="chat", task="fact", group="a", example="1", bytes=42, request="one")
    trial.frozen(phase / "plan.json", {"requests": [dict(case, arm=a) for a in ("a", "b")]})
    trial.frozen(phase / "lookup.json", [0, 0])
    monkeypatch.setattr(trial, "OUT", tmp_path)
    with pytest.raises(ValueError, match="Every frozen request"):
        trial.summarize("confirmation")
    grade = dict(request="one", value=None, status="reader_failed", protocol=None)
    (phase / "grades.jsonl").write_text(json.dumps(grade) + "\n", encoding="utf8")
    monkeypatch.setattr(trial, "_meter_rows", lambda *_: [])
    with pytest.raises(ValueError, match="settled receipt"):
        trial.summarize("confirmation")
    receipt = dict(
        stage="turn.answer",
        case_id="confirmation/chat/1",
        elapsed_ms=200,
        actual=5,
        prompt=30,
        completion=7,
        served_model=trial.campaign.STUDENT,
        candidate_hash=hashlib.sha256(b"one").hexdigest(),
    )
    monkeypatch.setattr(trial, "_meter_rows", lambda *_: [receipt])
    reports = trial.summarize("confirmation")
    for arm in ("a", "b"):
        assert reports[arm]["missing"] == 1
        assert reports[arm]["fitness"] == 0
        assert reports[arm]["tokens"] == 37
        assert reports[arm]["usd"] == 0.000005
