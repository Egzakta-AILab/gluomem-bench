import pytest

from gluomem_bench.optimization.multitask_contrast import paired_report
from gluomem_bench.optimization.multitask_objective import TaskKey


def _grade(value, *, protocol="same", status="scored", size=100):
    return dict(value=value, protocol=protocol, metric="native", status=status, bytes=size)


def test_native_pair_counts_group_macro_pooled_and_descriptive_omission():
    roster = (
        TaskKey("locomo", "temporal", "single-history", "a"),
        TaskKey("locomo", "temporal", "single-history", "b"),
        TaskKey("locomo", "temporal", "single-history", "c"),
        TaskKey("locomo", "temporal", "other-history", "d"),
        TaskKey("beam", "ordering", "beam-history", "e"),
    )
    old = dict(zip(roster, map(_grade, [0, 0, 0, 1, 0.5]), strict=True))
    new = dict(zip(roster, map(_grade, [1, 1, 1, 0, 0.5]), strict=True))
    report = paired_report(roster, old, new)

    assert report["overall"]["pooled_normalized_delta"] == 0.4
    assert report["overall"]["benchmark_task_group_macro_delta"] == 0
    assert report["uncertainty"]["single_group_datasets"] == ["beam"]
    assert report["uncertainty"]["population_interval"] is None
    locomo = next(r for r in report["tasks"] if r["dataset"] == "locomo")
    assert (locomo["wins"], locomo["ties"], locomo["losses"]) == (3, 0, 1)
    assert locomo["full_roster_pooled_delta_bounds"] == [0.5, 0.5]
    assert report["leave_one_benchmark_out"]["benchmark_task_group_macro_delta"] == {
        "locomo": 0,
        "beam": 0,
    }


def test_missing_native_verdict_does_not_create_loss_and_receipts_stay_paired():
    roster = (
        TaskKey("locomo", "temporal", "h", "a"),
        TaskKey("locomo", "temporal", "h", "b"),
    )
    old = {roster[0]: _grade(1), roster[1]: _grade(1)}
    new = {roster[0]: _grade(None, status="unjudged", size=200)}
    report = paired_report(roster, old, new)

    (task,) = report["tasks"]
    assert task["losses"] == 0
    assert task["baseline_only"] == 2
    assert task["full_roster_pooled_delta_bounds"] == [-1, 0]
    assert report["overall"]["pooled_normalized_delta"] is None
    assert report["overall"]["working_objective_delta"] == -1
    assert report["resources"]["bytes"]["mean_delta"] == 100
    assert report["resources"]["bytes"]["paired"] == 1


def test_protocol_drift_and_unplanned_receipts_fail_closed():
    key = TaskKey("beam", "temporal", "h", "a")
    old = {key: _grade(0.5)}
    with pytest.raises(ValueError, match="Incompatible"):
        paired_report((key,), old, {key: _grade(0.5, protocol="different")})
    with pytest.raises(ValueError, match="matching grade keys"):
        paired_report((key,), old, {TaskKey("beam", "temporal", "h", "b"): _grade(0.5)})


def test_native_ordering_scalar_matches_its_saved_json_representation():
    from numpy import float64

    key = TaskKey("beam", "ordering", "history", "e")
    result = paired_report((key,), {key: _grade(float64(0.25))}, {key: _grade(0.75)})
    assert result["tasks"][0]["group_macro_delta"] == 0.5
