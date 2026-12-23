import numpy as np
import pytest

pytest.importorskip("sklearn")

from gluomem_bench.optimization.compact_encoder_live import envelope, judge_plan  # noqa: E402
from gluomem_bench.optimization.compact_joint_answers import (  # noqa: E402
    choices,
    feasible,
    features,
    weights,
)


def test_identical_answers_receive_one_blinded_meeting_grade():
    row = dict(id="q", query="What was decided?", gold="Wait.", packets=dict(a="", b="", c=""))
    answers = {"x": dict(status="ok", answer="Wait."), "y": dict(status="incomplete", answer="")}
    lookup = {("q", a): k for a, k in zip("abc", ("x", "x", "y"), strict=True)}
    jobs, plan = judge_plan([row], lookup, answers)
    sig, labels = plan["q"]
    assert sig in jobs
    assert list(labels.values()) == [["a", "b"]]
    assert envelope(jobs[sig][1], 16) != envelope(jobs[sig][1], 128)


def test_joint_scores_balance_histories_within_tasks_and_families():
    rows = [
        dict(domain="a", task="x", group="h1"),
        dict(domain="a", task="x", group="h1"),
        dict(domain="a", task="x", group="h2"),
        dict(domain="a", task="y", group="h1"),
        dict(domain="b", task="x", group="h1"),
    ]
    np.testing.assert_allclose(weights(rows), [0.125, 0.125, 0.25, 0.5, 1])


def test_packet_selector_can_fall_back_and_uses_only_source_signals():
    assert len(features("food?", "", "")) == 12
    assert features("food?", "food", "food")[8:10] == [1, 1]
    assert choices(np.array([[-0.1, -0.2], [0.05, 0.04], [-0.1, 0.11]]), 0).tolist() == [0, 1, 2]
    assert not feasible(dict(delta=0, worst=-0.05, savings=0.4, missing=0))
    assert not feasible(dict(delta=0, worst=0, savings=0.4, missing=1))
