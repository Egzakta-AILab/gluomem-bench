import pytest

from gluomem_bench.optimization.multitask_objective import TaskKey
from gluomem_bench.optimization.scaled_dense_live import _dense_gate


def _scores(values):
    return {key: {"value": value, "protocol": "native"} for key, value in values.items()}


@pytest.fixture
def roster():
    return (
        TaskKey("a", "task", "a-group", "item-1"),
        TaskKey("b", "task", "b-group", "item-2"),
        TaskKey("c", "task", "c-group", "item-3"),
    )


def test_dense_gate_can_confirm_worst_family_gain_without_positive_macro(roster):
    old = _scores(dict(zip(roster, (0.4, 0.6, 0.8), strict=True)))
    new = _scores(dict(zip(roster, (0.45, 0.54, 0.74), strict=True)))
    result = _dense_gate(roster, old, new)
    assert result["worst_family_delta"] == pytest.approx(0.05)
    assert result["macro_delta"] < 0
    assert result["pass"]


def test_dense_gate_rejects_large_family_regression_despite_macro_gain(roster):
    old = _scores(dict(zip(roster, (0.4, 0.6, 0.8), strict=True)))
    new = _scores(dict(zip(roster, (0.6, 0.52, 0.9), strict=True)))
    result = _dense_gate(roster, old, new)
    assert result["macro_delta"] > 0
    assert result["family_deltas"]["b"] == pytest.approx(-0.08)
    assert not result["pass"]


def test_dense_gate_requires_a_paired_native_outcome_in_every_task(roster):
    old = _scores(dict(zip(roster, (0.4, 0.6, 0.8), strict=True)))
    new = _scores(dict(zip(roster, (0.6, 0.9, None), strict=True)))
    result = _dense_gate(roster, old, new)
    assert result["tasks_without_pairs"] == [("c", "task")]
    assert not result["pass"]
