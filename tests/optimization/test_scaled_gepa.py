import json

import pytest

from gluomem_bench.optimization.scaled_gepa import search


def test_real_gepa_admits_training_stratum_tradeoff_and_keeps_aggregate_winner():
    pytest.importorskip("gepa")
    scores = {"word": (0.9, 0.1), "char": (0.1, 0.8), "phrase": (0.6, 0.7)}
    evaluated = []
    reflected = []

    def evaluate(policy):
        evaluated.append(policy)
        first, second = scores[policy["ranker"]]
        return {
            "fitness": (first + second) / 2,
            "strata": [
                {"dataset": "dry", "task": "lookup", "fitness": first, "miss_at_20": 2},
                {
                    "dataset": "dry",
                    "task": "summary",
                    "fitness": second,
                    "packing_drops": 4,
                    "unsupported": 1,
                    "raw_text": "this must stay out of the reflection",
                },
            ],
        }

    def teacher(payload):
        reflected.append(payload)
        return '{"ranker":"char","fusion":"rrf10"}'

    result = search(
        {"ranker": "word", "fusion": "rrf60"},
        {"ranker": ["word", "char", "phrase"], "fusion": ["rrf10", "rrf60"]},
        evaluate,
        attempts=6,
        seed=42,
        teacher=teacher,
    )

    assert len(reflected) == 1
    feedback = reflected[0]["training_feedback"]
    assert feedback[0]["miss_at_20"] == 2
    assert feedback[1]["packing_drops"] == 4
    assert feedback[1]["unsupported"] == 1
    assert "raw_text" not in feedback[1]
    assert [policy["ranker"] for policy in evaluated] == ["word", "char", "phrase"]
    assert all(policy["fusion"] == "rrf60" for policy in evaluated)
    assert result["distinct_evaluations"] == 3
    assert result["proposals"][0]["admitted"]
    assert result["proposals"][0]["source"] == "teacher"
    assert result["train_strata_frontier"][1]["candidates"] == [evaluated[1]]
    assert result["winner"] == evaluated[2]
    assert result["gepa_version"]
    json.dumps(result, allow_nan=False)


def test_invalid_teacher_proposal_falls_back_to_distinct_local_evaluation():
    pytest.importorskip("gepa")
    result = search(
        {"depth": 0},
        {"depth": [0, 24]},
        lambda policy: {
            "fitness": 0.5,
            "strata": [{"dataset": "dry", "task": "lookup", "fitness": 0.5}],
        },
        attempts=2,
        seed=42,
        teacher=lambda payload: {"depth": True},
    )
    assert result["distinct_evaluations"] == 2
    assert result["proposals"][0]["teacher_status"] == "invalid"
    assert result["proposals"][0]["candidate"] == {"depth": 24}
