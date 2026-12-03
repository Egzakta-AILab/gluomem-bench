import numpy as np
import pytest

from gluomem_bench.optimization import scale_joint_budget as joint
from gluomem_bench.optimization import scale_transfer_data as data
from gluomem_bench.optimization import scale_transfer_live as live
from gluomem_bench.optimization.scaled_ada import DEFAULT_PYTHON, search


@pytest.mark.parametrize(
    ("answer", "explained", "expected"),
    [
        (" b. ", False, "B"),
        ("A or B", False, None),
        ("A\nB", False, None),
        ("The first option fits.\nFinal: A", True, "A"),
        ("The first option fits. Final: A", True, None),
        ("Final: C\nMore text", True, None),
        ("Final: E", True, None),
    ],
)
def test_choice_requires_the_frozen_output_format(answer, explained, expected):
    assert live.choice(answer, explained) == expected


def test_pairing_counts_missing_as_zero_and_weights_each_history_equally():
    left = {
        "a": {"group": "first", "value": None},
        "b": {"group": "first", "value": 1},
        "c": {"group": "second", "value": 1},
    }
    right = {case: {"value": value} for case, value in zip(left, [1, 0, 0], strict=True)}
    result = live.paired(left, right)
    assert (result["wins"], result["ties"], result["losses"]) == (2, 0, 1)
    assert result["delta_group"] == 0.5
    assert result["complete"] == 2
    assert result["delta_complete_pooled"] == 1


def test_chunker_and_packer_respect_utf8_bytes_and_separator_cost():
    chunks, parents = data.chunks(["😀éé", " blue sky"], 4)
    assert chunks == ["😀", "éé", "blue", "sky"]
    assert parents.tolist() == [0, 0, 1, 1]
    with pytest.raises(ValueError, match="cannot fit"):
        data.chunks(["😀"], 3)

    history = object.__new__(data.History)
    history.text = ["😀", "éé"]
    history.size = np.array([5, 5])
    ranks = (np.array([1, 2], dtype=float), np.array([0, 0], dtype=float))
    assert history.packet(ranks, (0, 0, 0), 8) == ("éé", [1])
    assert history.packet(ranks, (0, 0, 0), 9) == ("😀\néé", [0, 1])


@pytest.mark.parametrize(("arm", "byte_cap"), [("compact", 2048), ("semantic", 4096)])
def test_dispatch_rejects_one_byte_above_frozen_lane_limit(monkeypatch, arm, byte_cap):
    packet = "é" * (byte_cap // 2)
    row = {"id": "p", "query": "Pick one", "choices": list("abcd"), "packets": {arm: packet}}
    monkeypatch.setattr(
        live, "read_json", lambda _: [{"id": "p", "packets": {arm: live.sha(row["packets"][arm])}}]
    )
    jobs, keys = live.payloads("persona", [row])
    assert jobs[keys["p", arm]][0] == "p"
    row["packets"][arm] += "x"
    with pytest.raises(ValueError, match="Packet exceeds allowance"):
        live.payloads("persona", [row])


def test_joint_lane_signal_and_sufficiency_boundaries():
    features = {"query_terms": 29, "coverage": 50, "small_bytes": 85, "small_lines": 30}
    assert not joint.small(None, features)
    assert joint.small("all", features)
    assert joint.small(joint.BASE, features)
    assert not joint.small(joint.BASE, features | {"coverage": 49})
    assert not joint.small(joint.BASE, features | {"query_terms": 30})
    assert joint.small(joint.BASE | {"sense": "high"}, features | {"query_terms": 30})


def test_joint_promotion_requires_every_exact_boundary_and_no_new_errors():
    baseline = dict(
        tokens=100,
        fitness=1,
        datasets={"test": 1},
        strata=[{"dataset": "test", "task": "abstention", "fitness": 1}],
        safety=dict.fromkeys(joint.SAFETY, 0),
        missing=0,
    )
    boundary = baseline | {
        "tokens": 90,
        "fitness": 0.99,
        "datasets": {"test": 0.96},
        "strata": [{"dataset": "test", "task": "abstention", "fitness": 0.96}],
    }
    assert all(joint.comparison(boundary, baseline)["gates"].values())
    assert not joint.comparison(boundary | {"tokens": 91}, baseline)["gates"]["tokens"]
    assert not joint.comparison(boundary | {"fitness": 0.989}, baseline)["gates"]["macro"]
    assert not joint.comparison(boundary | {"datasets": {"test": 0.959}}, baseline)["gates"][
        "family"
    ]
    bad_strata = [{"dataset": "test", "task": "abstention", "fitness": 0.959}]
    assert not joint.comparison(boundary | {"strata": bad_strata}, baseline)["gates"]["abstention"]
    assert not joint.comparison(boundary | {"missing": 1}, baseline)["gates"]["no_new_errors"]
    safety = baseline["safety"] | {"unsafe_fills": 1}
    assert not joint.comparison(boundary | {"safety": safety}, baseline)["gates"]["no_new_errors"]


@pytest.mark.skipif(not DEFAULT_PYTHON.is_file(), reason="Separate SkyDiscover environment missing")
def test_ada_migration_reproduces_across_parent_hash_seeds(monkeypatch):
    base = dict.fromkeys("abcdef", 0)
    space = {field: (0, 1, 2) for field in base}

    def evaluate(policy):
        score = sum(policy.values()) / 12
        return {"fitness": score, "strata": [{"dataset": "test", "task": "copy", "fitness": score}]}

    monkeypatch.setenv("PYTHONHASHSEED", "13")
    first = search(base, space, evaluate, attempts=24, seed=31)
    monkeypatch.setenv("PYTHONHASHSEED", "1709")
    second = search(base, space, evaluate, attempts=24, seed=31)
    assert first == second
