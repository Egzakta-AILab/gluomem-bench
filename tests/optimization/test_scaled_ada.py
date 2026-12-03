"""Exercise the real AdaEvolve worker when its pinned environment is installed."""

from __future__ import annotations

import json

import pytest

from gluomem_bench.optimization.scaled_ada import DEFAULT_PYTHON, SKYDISCOVER_COMMIT, search


@pytest.mark.skipif(not DEFAULT_PYTHON.is_file(), reason="Separate SkyDiscover environment missing")
def test_scaled_search_scores_distinct_valid_policies_and_keeps_adaptive_archive():
    base = dict.fromkeys("abcdefg", 0) | {"fixed": "baseline"}
    space = {field: (0, 1, 2) for field in "abcdefg"}
    scored = []
    feedback = []

    def valid(policy):
        return policy["a"] <= policy["b"]

    def evaluate(policy):
        assert valid(policy)
        assert policy["fixed"] == "baseline"
        scored.append(policy)
        first = sum(policy[field] for field in "abc") / 6
        second = sum(policy[field] for field in "defg") / 8
        return {
            "fitness": (first + second) / 2,
            "strata": [
                {"dataset": "example", "task": "a", "fitness": first, "private": "discard"},
                {"dataset": "example", "task": "b", "fitness": second, "recall": second},
            ],
        }

    def teacher(parent, report):
        feedback.append(report)
        assert "private" not in report["strata"][0]
        assert "recall" in report["strata"][1]
        if report["iteration"] == 1:
            return parent | {"b": 1, "d": 2}
        return parent | {"a": 2, "b": 0}

    result = search(base, space, evaluate, attempts=32, seed=42, teacher=teacher, validate=valid)

    assert result["skydiscover"]["commit"] == SKYDISCOVER_COMMIT
    assert result["python"].startswith("3.13.")
    assert result["archive"]["use_adaptive_search"]
    assert result["archive"]["use_ucb_selection"]
    assert result["archive"]["iteration"] == 31
    assert len(result["archive_members"]) >= 2
    trials = result["evaluations"]
    assert [row["policy"] for row in trials] == scored
    assert scored[0] == base
    assert len({json.dumps(policy, sort_keys=True) for policy in scored}) == 32
    assert result["winner"] == max(trials, key=lambda row: row["fitness"])["policy"]
    assert trials[1]["operator"] == "teacher"
    assert trials[4]["teacher"] == "rejected"
    assert {"teacher", "mutation", "crossover"} <= {row["operator"] for row in trials}
    assert any(len(row["changed"]) > 2 for row in trials[1:])
    assert [row["iteration"] for row in feedback] == [1, 4, 8, 12, 16, 20, 24, 28]


def test_scaled_search_rejects_invalid_seed_before_launching_worker():
    with pytest.raises(ValueError, match="seed policy violates"):
        search(
            {"a": 0},
            {"a": [0, 1]},
            lambda policy: {},
            attempts=1,
            seed=1,
            validate=lambda policy: False,
        )
