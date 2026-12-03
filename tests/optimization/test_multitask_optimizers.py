from collections import Counter

import pytest

from gluomem_bench.optimization.multitask_optimizers import JointCandidate, run_joint_optimizer
from gluomem_bench.optimization.multitask_search import PROGRAM_BASELINE, PROGRAM_CHALLENGER


def test_candidate_validation_rejects_duplicate_keys_and_unsupported_program():
    with pytest.raises(ValueError, match="unique"):
        JointCandidate.decode('{"instructions":"first","instructions":"second","program":{}}')
    with pytest.raises(ValueError, match="bounded language"):
        JointCandidate.decode(
            '{"instructions":"first",'
            '"program":{"architecture":"fusion","window":0,"neighbors":0,"pack":"rank"}}'
        )


def test_gepa_caps_proposals_and_scores_unique_candidates_once():
    initial = JointCandidate("original", PROGRAM_BASELINE)
    manual = JointCandidate("manual revision", PROGRAM_CHALLENGER)
    better = JointCandidate("candidate revision", PROGRAM_CHALLENGER)
    score_calls = Counter()
    fitness = {initial: 0.35, manual: 0.4, better: 0.6}

    def score(candidate):
        score_calls[candidate] += 1
        value = fitness[candidate]
        return {
            "fitness": value,
            "strata": [
                {
                    "dataset": dataset,
                    "task": "single",
                    "fitness": value,
                    "private_source": "private source text",
                }
                for dataset in ("dataset-a", "dataset-b")
            ],
        }

    replies = iter((initial.encode(), "not JSON", better.encode()))
    messages_sent = []

    def teacher(messages, *, max_output_tokens):
        messages_sent.extend(messages)
        return next(replies)

    winner, trace = run_joint_optimizer(
        "gepa", seed_candidate=initial, manual_candidate=manual, score=score, teacher=teacher
    )
    assert winner == better
    assert list(score_calls.values()) == [1, 1, 1]
    assert trace["proposal_calls"] == 3
    assert [row["status"] for row in trace["proposals"]] == ["duplicate", "invalid", "proposed"]
    assert all("private source text" not in message["content"] for message in messages_sent)
