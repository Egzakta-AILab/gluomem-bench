import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace

import pytest

from gluomem_bench.optimization import confirmation
from gluomem_bench.optimization.evaluation import (
    CandidateOutput,
    Claim,
    RetrievalPolicy,
    load_workload,
    run_candidate,
)


def _artifact(path, policy=None):
    policy = policy or RetrievalPolicy(min_score=0.35)
    path.write_text(
        json.dumps({"search": {"winner": {"policy": asdict(policy)}}}), encoding="utf-8"
    )
    return path


def test_dev_comparison_is_paired_and_reports_insufficient_families(tmp_path):
    left = _artifact(tmp_path / "left.json")
    right = _artifact(tmp_path / "right.json")
    result = confirmation.compare_winners(left, right)
    assert result["split"] == "dev"
    assert result["status"] == "insufficient_families"
    assert result["family_count"] == 3
    assert result["case_count"] == 17
    for lane in result["lanes"].values():
        assert lane["delta_right_minus_left"] == 0
        assert lane["paired_family_bootstrap_95"] == (0, 0)
        assert not any(lane["left_gates"].values())
        assert not any(lane["right_gates"].values())


def test_pair_bootstrap_resamples_deltas_instead_of_unpaired_outcomes():
    # Every family has the same positive shift, regardless of baseline quality.
    values = (0.25, 0.25, 0.25, 0.25)
    assert confirmation._interval(values) == (0.25, 0.25)
    heterogeneous = (-1.0, 0.0, 1.0)
    lo, hi = confirmation._interval(heterogeneous)
    assert lo < 0 < hi


def test_a_gate_vetoes_even_small_cohort_comparisons(tmp_path, monkeypatch):
    left = _artifact(tmp_path / "left.json")
    right = _artifact(tmp_path / "right.json", RetrievalPolicy(min_score=0.13))

    def misleading_candidate(data, policy):
        if policy.min_score == 0.13:
            return CandidateOutput(
                "grounded",
                claims=(Claim("An invented unsupported statement.", (data.sources[0].record_id,)),),
            )
        return run_candidate(data, policy)

    monkeypatch.setattr(confirmation, "run_candidate", misleading_candidate)
    report = confirmation.compare_winners(left, right)
    assert report["status"] == "rejected_hard_gate"
    assert not report["sufficient_families"]
    assert report["lanes"]["ordinary"]["right_gates"]["unsupported_attribution"] > 0


def test_malformed_or_mutated_guard_artifact_is_rejected(tmp_path):
    left = _artifact(tmp_path / "left.json")
    right = _artifact(tmp_path / "right.json", RetrievalPolicy(scope_guard=False))
    with pytest.raises(ValueError, match="altered evaluator guard"):
        confirmation.compare_winners(left, right)
    right.write_text('{"search": {}, "search": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON properties"):
        confirmation.compare_winners(left, right)


@pytest.fixture
def isolated_ledger(tmp_path, monkeypatch):
    ledger = tmp_path / "canonical.sqlite3"
    with closing(sqlite3.connect(ledger)):
        pass
    monkeypatch.setattr(confirmation, "DEFAULT_LEDGER", ledger)
    monkeypatch.setattr(confirmation, "_cohort_fingerprint", lambda split: "frozen-test-cohort")
    fake_cases = tuple(replace(case, split="sealed") for case in load_workload("dev"))
    monkeypatch.setattr(confirmation, "load_workload", lambda split: fake_cases)
    return ledger


def test_sealed_claim_is_aggregate_only_and_never_repeatable(tmp_path, isolated_ledger):
    left = _artifact(tmp_path / "left.json")
    right = _artifact(tmp_path / "right.json")
    report = confirmation.compare_winners(left, right, sealed=True)
    assert report["split"] == "sealed"
    raw = json.dumps(report)
    assert "library-events" not in raw
    assert "case_scores" not in raw
    with closing(sqlite3.connect(isolated_ledger)) as db:
        assert db.execute("SELECT cohort_sha256 FROM retrieval_confirmation_claims").fetchall() == [
            ("frozen-test-cohort",)
        ]
    with pytest.raises(ValueError, match="already claimed"):
        confirmation.compare_winners(right, left, sealed=True)


def test_sealed_claim_survives_scoring_error(tmp_path, isolated_ledger, monkeypatch):
    left = _artifact(tmp_path / "left.json")
    right = _artifact(tmp_path / "right.json")

    def fail(split):
        raise RuntimeError("interrupted after claim")

    monkeypatch.setattr(confirmation, "load_workload", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        confirmation.compare_winners(left, right, sealed=True)
    with pytest.raises(ValueError, match="already claimed"):
        confirmation.compare_winners(left, right, sealed=True)


def test_cohort_fingerprint_uses_active_fixture_but_paths_do_not_define_cohort(tmp_path):
    from gluomem_bench.optimization.evaluation import fixture_root, use_workload

    bundled = fixture_root()
    original = confirmation._cohort_fingerprint("sealed")
    for name in ("sealed_inputs.json", "sealed_expected.json"):
        (tmp_path / name).write_text(
            bundled.joinpath(name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    with use_workload(tmp_path):
        assert confirmation._cohort_fingerprint("sealed") == original
        path = tmp_path / "sealed_inputs.json"
        contents = json.loads(path.read_text(encoding="utf-8"))
        contents[0]["requests"][0]["request"] += " New invented wording."
        path.write_text(json.dumps(contents), encoding="utf-8")
        assert confirmation._cohort_fingerprint("sealed") != original
    assert confirmation._cohort_fingerprint("sealed") == original
