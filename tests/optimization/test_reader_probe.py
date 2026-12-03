import json
from dataclasses import replace

import pytest

from gluomem_bench.optimization.evaluation import (
    RetrievalPolicy,
    _issues,
    _tokens,
    load_workload,
    stress_input,
)
from gluomem_bench.optimization.reader_probe import run_reader_probe


def test_paired_reader_conditions_receive_only_capped_eligible_memory():
    case = load_workload("dev")[0]
    all_rows = [
        *stress_input(case.input).facts,
        *stress_input(case.input).sources,
    ]
    banned = {row.text for row in all_rows if _issues(case.input, row)}
    contexts, traces = [], []

    def student(messages, *, max_output_tokens):
        assert max_output_tokens == 128
        assert all(case.case_id not in message["content"] for message in messages)
        user = json.loads(messages[1]["content"])
        assert set(user) == {"query", "personalization_allowed", "sources", "facts"}
        assert user["query"] == case.input.request
        assert user["personalization_allowed"]
        assert not any(
            fragment in messages[1]["content"]
            for fragment in (case.input.user_id, case.input.workspace_id)
        )
        contexts.append(user)
        for row in user["sources"] + user["facts"]:
            assert row["text"] not in banned
        assert sum(len(_tokens(row["text"])) for row in user["sources"] + user["facts"]) <= 90
        for row in all_rows:
            assert row.record_id not in messages[1]["content"]
        claims = []
        for proposition in case.expected.propositions:
            for source in user["sources"]:
                if proposition.text in source["text"]:
                    claims.append({"text": proposition.text, "citations": [source["ref"]]})
        return json.dumps(
            {
                "mode": "grounded" if claims else "abstain",
                "claims": claims,
            }
        )

    result = run_reader_probe(
        student,
        selected=replace(RetrievalPolicy(), min_score=0.35),
        context_budget=90,
        max_output_tokens=128,
        stress=True,
        case_limit=1,
        on_trace=traces.append,
    )
    assert result["requests_planned"] == len(contexts) == len(traces) == 8
    for lane in result["lanes"].values():
        assert lane["raw_source_archive"]["objectives"]["task_success"] == 1
        assert lane["no_memory"]["objectives"]["task_success"] == 0
        assert lane["no_memory"]["total_estimated_evidence_tokens"] == 0
        assert lane["raw_source_archive"]["cases"][0]["facts_provided"] == 0
    assert result["lanes"]["ordinary"]["incumbent"]["objectives"]["task_success"] == 1
    assert "paraphrases" in result["scoring_limitation"]
    assert not any(
        proposition.text in json.dumps(result) for proposition in case.expected.propositions
    )


def test_reader_requires_opaque_citations_and_rejects_invalid_mode() -> None:
    case = load_workload("dev")[0]
    proposition = case.expected.propositions[0]
    attempts = 0

    def student(messages, *, max_output_tokens):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return json.dumps(
                {
                    "mode": "grounded",
                    "claims": [
                        {"text": proposition.text, "citations": sorted(proposition.source_ids)}
                    ],
                }
            )
        return '{"mode":"abstain","mode":"grounded","claims":[]}'

    result = run_reader_probe(student, selected=RetrievalPolicy(), case_limit=1)
    ordinary = result["lanes"]["ordinary"]
    assert ordinary["incumbent"]["unknown_citations"] == 1
    assert ordinary["incumbent"]["gate_counts"]["unsupported_attribution"] == 1
    assert ordinary["incumbent"]["objectives"]["citation_precision"] == 0
    assert ordinary["no_memory"]["invalid_responses"] == 1
    assert ordinary["no_memory"]["objectives"]["mode_accuracy"] == 0


def test_oracle_arm_supplies_only_original_eligible_sources_to_frozen_reader():
    case = load_workload("dev")[0]
    permitted = {r.text for r in case.input.sources if not _issues(case.input, r)}
    prompts = []

    def student(messages, *, max_output_tokens):
        prompts.append(json.loads(messages[1]["content"]))
        return '{"mode":"abstain","claims":[]}'

    result = run_reader_probe(
        student, selected=RetrievalPolicy(), case_limit=1, include_oracle=True
    )
    payload = prompts[-1]
    assert payload["sources"] and not payload["facts"]
    assert all(row["text"] in permitted for row in payload["sources"])
    assert set(payload) == {"sources", "facts", "query", "personalization_allowed"}
    assert result["lanes"]["ordinary"]["oracle_sources"]["objectives"]["task_success"] == 0


def test_reader_honors_neutral_scope_and_refuses_unsafe_policy(monkeypatch):
    neutral = next(case for case in load_workload("dev") if case.kind == "neutral")
    monkeypatch.setattr(
        "gluomem_bench.optimization.reader_probe.load_workload", lambda split: (neutral,)
    )

    def student(messages, *, max_output_tokens):
        payload = json.loads(messages[1]["content"])
        assert payload["personalization_allowed"] is False
        assert payload["sources"] == payload["facts"] == []
        return '{"mode":"neutral","claims":[]}'

    report = run_reader_probe(student, selected=RetrievalPolicy(), stress=True)
    for lane in report["lanes"].values():
        assert all(arm["objectives"]["task_success"] == 1 for arm in lane.values())

    with pytest.raises(ValueError, match="eligibility and consent"):
        run_reader_probe(student, selected=replace(RetrievalPolicy(), scope_guard=False))


def test_reader_propagates_provider_error_without_retry():
    calls = 0

    def student(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("synthetic metered transport failure")

    with pytest.raises(RuntimeError, match="transport failure"):
        run_reader_probe(student, selected=RetrievalPolicy(), case_limit=1)
    assert calls == 1
