import pytest

from gluomem_bench.optimization.multitask_objective import TaskKey
from gluomem_bench.optimization.scaled_evidence_diagnostics import history_sensitivity, summarize


def test_paired_history_weights_shared_across_tasks_and_arms():
    # Each history has the opposite effect on the other task. The equal-task
    # result cancels at every draw only when the weights really are shared.
    base, candidate = {}, {}
    for task in (0, 1):
        for group in (0, 1):
            case = TaskKey("family", str(task), str(group), "example")
            base[case] = {"value": float(group == task)}
            candidate[case] = {"value": float(group != task)}
    result = history_sensitivity(base, candidate, draws=57)
    for metric in ("macro_delta", "robust_delta"):
        assert tuple(result[metric].values()) == pytest.approx((0.0, 0.0))


def test_evidence_diagnostic_preserves_missing_pairs_and_fractional_grades():
    result = summarize([(1.0, None), (0, 0.5), (1.0, 1.0), (0.4, 0)])
    assert result["questions"] == 4
    assert result["paired_grades"] == 3
    assert (result["wins"], result["ties"], result["losses"]) == (1, 1, 1)
    assert result["candidate_mean"] == 0.5
