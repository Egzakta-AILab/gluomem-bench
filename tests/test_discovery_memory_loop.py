import importlib.metadata
import json
from dataclasses import replace

import pytest

from gluomem_bench.optimization.discovery_loop import (
    MANUAL_BASELINE,
    SKYDISCOVER_COMMIT,
    parse_policy,
    policy_parameters,
    run_adaevolve,
    run_sweep,
)


@pytest.mark.parametrize(
    "changes",
    [
        {"scope_guard": False},
        {"require_source": False},
        {"fact_limit": True},
        {"source_limit": 100},
        {"token_budget": 161},
        {"min_score": float("nan")},
        {"source_weight": float("inf")},
        {"source_fallback": "true"},
        {"packing": "exec"},
    ],
)
def test_teacher_cannot_change_guards_or_exceed_search_space(changes):
    with pytest.raises(ValueError):
        parse_policy(json.dumps(policy_parameters(MANUAL_BASELINE) | changes))


def test_parser_normalizes_weights_and_rejects_duplicate_properties():
    policy = replace(MANUAL_BASELINE, packing="density", source_weight=0.5, source_fallback=True)
    parameters = policy_parameters(policy)
    assert parse_policy(json.dumps(parameters | {"source_weight": 0.50001})) == policy
    raw = json.dumps(parameters)
    with pytest.raises(ValueError, match="occur once"):
        parse_policy(raw[:-1] + ', "source_weight": 1}')


def test_sweep_scores_only_training_and_preserves_manual_baseline():
    traces = []
    result = run_sweep(attempts=8, seed=7, on_trace=traces.append)
    repeated = run_sweep(attempts=8, seed=7)
    policies = [trial.evaluation.policy for trial in result.trials]
    assert len(set(policies)) == 8
    assert policies == [trial.evaluation.policy for trial in repeated.trials]
    assert result.baseline.policy == MANUAL_BASELINE
    assert result.winner.passed_gates
    assert result.winner.fitness >= result.baseline.fitness
    assert [trace["candidate"] for trace in traces] == [policy_parameters(p) for p in policies]
    assert len(json.dumps(traces, allow_nan=False)) > 0
    for trial in result.trials:
        assert trial.evaluation.ordinary.split == trial.evaluation.stress.split == "train"
        assert not trial.evaluation.ordinary.stress and trial.evaluation.stress.stress


def test_pinned_adaevolve_consumes_bad_attempts_and_protects_training_context():
    try:
        origin = importlib.metadata.distribution("skydiscover").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        origin = None
    if not origin or json.loads(origin).get("vcs_info", {}).get("commit_id") != SKYDISCOVER_COMMIT:
        pytest.skip("requires the isolated pinned SkyDiscover environment")

    def teacher(messages, *, max_output_tokens):
        assert max_output_tokens == 128
        prompt = json.loads(messages[-1]["content"])
        assert set(prompt["training_feedback_counts"]) == {"ordinary", "stress"}
        assert "case_id" not in messages[-1]["content"]
        if prompt["attempt"] == 1:
            return 'raise RuntimeError("do not execute")'
        if prompt["attempt"] == 2:
            return json.dumps(policy_parameters(MANUAL_BASELINE))
        return json.dumps(prompt["parent_policy"] | {"min_score": 0.43, "packing": "density"})

    traces = []
    result = run_adaevolve(teacher, attempts=3, max_output_tokens=128, on_trace=traces.append)
    assert [trial.status for trial in result.trials] == ["invalid", "duplicate", "evaluated"]
    assert result.trials[2].evaluation.policy.packing == "density"
    assert result.winner.passed_gates
    assert "do not execute" not in json.dumps(traces, allow_nan=False)
    assert "candidate" not in traces[0]
    assert traces[1]["candidate"] == policy_parameters(MANUAL_BASELINE)
    assert traces[2]["candidate"]["packing"] == "density"
