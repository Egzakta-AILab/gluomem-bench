import json
from dataclasses import asdict, replace

import pytest

from gluomem_bench.llm.extraction_eval import Case, Claim, SealedSplitError, load_fixture
from gluomem_bench.optimization.gepa_loop import run_gepa


def _case(split, name):
    source = f"{name} lives in Belgrade."
    return Case(
        case_id=f"sample-{split}",
        task="fact_extraction",
        language="en",
        split=split,
        source_family=f"family-{split}",
        source=source,
        entities={name: ((name.lower(),),)},
        claims=(Claim("c1", ((("live",), ("lives",)), (("belgrade",),)), source, name),),
    )


def test_gepa_runs_actual_mutation_and_keeps_validation_out_of_reflection():
    train, dev = _case("train", "Pia"), _case("dev", "Tess")
    sealed = _case("sealed_test", "Maya")
    source = replace(load_fixture(), cases=(train, dev, sealed))
    attempts, proposals, traces = [], [], []
    revised = "Use the exact supporting sentence for the durable memory claim."

    def student(messages, *, max_output_tokens):
        system, user = [message["content"] for message in messages]
        attempts.append((system, user, max_output_tokens))
        source_text = next(case.source for case in (train, dev) if case.source in user)
        if revised in system:
            return json.dumps({"claims": [{"text": source_text, "verbatim_span": source_text}]})
        return json.dumps({"claims": [{"text": source_text, "verbatim_span": "fabricated quote"}]})

    def teacher(messages, *, max_output_tokens):
        proposals.append((json.loads(messages[-1]["content"]), max_output_tokens))
        return revised

    result = run_gepa(
        student=student,
        teacher=teacher,
        fixture=source,
        max_metric_calls=5,
        seed=42,
        student_output_tokens=240,
        teacher_output_tokens=160,
        on_trace=traces.append,
    )

    assert result.gepa.instructions == revised
    assert result.gepa.validation_score > result.original.validation_score
    assert result.gepa.validation_score > result.manual.validation_score
    assert result.candidate_scores == (
        result.original.validation_score,
        result.gepa.validation_score,
    )
    assert result.parents == ((None,), (0,))
    assert result.pareto_front == {dev.case_id: (1,)}
    assert result.metric_calls == len(attempts) == 5
    assert len(traces) == 5
    assert {trace["case_id"] for trace in traces if trace["trace_captured"]} == {train.case_id}
    assert {trace["case_id"] for trace in traces} == {train.case_id, dev.case_id}
    assert all(len(trace["candidate_sha256"]) == 64 for trace in traces)
    assert train.source not in json.dumps(traces)
    assert result.reflection_calls == len(proposals) == 1
    assert {limit for _, _, limit in attempts} == {240}
    assert all(sealed.source not in user for _, user, _ in attempts)
    proposal, limit = proposals[0]
    assert limit == 160 and proposal["predictor"] == "event_claims"
    (trace,) = proposal["execution_traces"]
    assert trace["Inputs"]["source_text"] == train.source
    assert "fabricated quote" in trace["Generated output"]
    assert "copy it exactly" in trace["Feedback"].lower()
    assert dev.source not in json.dumps(proposal)
    assert sealed.source not in json.dumps(asdict(result))


def test_gepa_refuses_overlap_and_relabelled_sealed_source_before_model_calls():
    def model(*args, **kwargs):
        pytest.fail("model called before validating the split")

    train, dev = _case("train", "Pia"), _case("dev", "Tess")
    frozen = load_fixture()
    for overlapping, error in (
        (replace(dev, source_family=train.source_family), ValueError),
        (replace(frozen.select(splits=("sealed_test",))[0], split="dev"), SealedSplitError),
    ):
        fixture = replace(frozen, cases=(train, overlapping))
        with pytest.raises(error):
            run_gepa(student=model, teacher=model, max_metric_calls=5, fixture=fixture)


def test_gepa_meters_teacher_failure_without_upstream_retry():
    source = replace(load_fixture(), cases=(_case("train", "Pia"), _case("dev", "Tess")))
    calls = 0

    def teacher(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("transport refused the request")

    with pytest.raises(RuntimeError, match="transport refused"):
        run_gepa(
            student=lambda *args, **kwargs: '{"claims":[]}',
            teacher=teacher,
            max_metric_calls=5,
            fixture=source,
        )
    assert calls == 1


def test_gepa_can_search_consolidation_without_sending_expected_action_to_student():
    rows = [
        {
            "split": split,
            "source_family": f"consolidation-{split}",
            "case_id": f"consolidation-{split}",
            "new_claim": f"{name} now lives in Novi Sad.",
            "candidates": [
                {
                    "frame_id": 3,
                    "content": f"{name} lives in Belgrade.",
                    "gold_metadata": "never sent",
                },
            ],
            "expected_action": "SUPERSEDE",
            "expected_target_frame_id": 3,
        }
        for split, name in (("train", "Pia"), ("dev", "Tess"))
    ]
    revised = "REVISED: use the exact frame for an explicit update."

    def student(messages, *, max_output_tokens):
        system, user = [message["content"] for message in messages]
        assert "gold_metadata" not in user
        assert "expected_action" not in user
        if revised in system:
            return '{"decision":{"action":"SUPERSEDE","target_frame_id":3}}'
        return '{"decision":{"action":"ADD"}}'

    def teacher(messages, *, max_output_tokens):
        (trace,) = json.loads(messages[-1]["content"])["execution_traces"]
        assert "SUPERSEDE" in trace["Feedback"]
        return revised

    result = run_gepa(
        student=student,
        teacher=teacher,
        task="consolidate",
        consolidation_cases=rows,
        max_metric_calls=5,
    )
    assert result.gepa.validation_score == 1.0
    assert result.gepa.instructions == revised
