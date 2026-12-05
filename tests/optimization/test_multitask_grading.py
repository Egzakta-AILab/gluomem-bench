import json
from types import SimpleNamespace

from gluomem_bench.optimization.multitask_grading import (
    NativeGrader,
    build_grader,
    normalize_mab_prediction,
)


def _sample(dataset, *, task="temporal", example_id="question"):
    return SimpleNamespace(dataset=dataset, id=example_id, task=task, query="When?", gold="Now")


def test_missing_native_scorer_is_unavailable_without_judge_call(tmp_path):
    grader = build_grader([tmp_path])

    def invoke(*args, **kwargs):
        raise AssertionError("Missing scorer must stop before invoking judge")

    grade = grader.score(_sample("longmemeval_s"), "Now", invoke)
    assert grade["status"] == "unavailable"
    assert grade["value"] is None
    assert grade["judge_calls"] == 0


def test_longmemeval_preserves_abstention_and_verdict_format():
    calls = []

    def prompt(*args, **kwargs):
        calls.append((args, kwargs))
        return "pinned rubric"

    def invoke(messages, *, max_output_tokens):
        assert messages == [{"role": "user", "content": "pinned rubric"}]
        assert max_output_tokens == 256
        return "probably yes"

    grader = NativeGrader(judge_model="test", lme_prompt=prompt)
    sample = _sample("longmemeval_s_disjoint", task="abstention", example_id="q_abs")
    sample.native_task = "knowledge-update"
    grade = grader.score(sample, "I don't know", invoke)
    assert grade["status"] == "unjudged"
    assert grade["value"] is None
    assert grade["judge_calls"] == 1
    assert calls[0][0][0] == "knowledge-update"
    assert calls[0][1]["abstention"]


def test_beam_uses_tau_without_f1_and_limits_alignment_calls():
    sample = _sample("beam_128k", task="event_ordering")
    sample.gold = json.dumps(["event x", "event y"])

    def evaluate(category, rubric, prediction, question, invoke):
        assert category == "event_ordering"
        reply = invoke("equivalence", [{"role": "user", "content": "same event?"}])
        assert reply == "YES"
        return {"tau_norm": 0.5, "f1": 0.5, "final_score": 0.25}

    def invoke(messages, *, max_output_tokens):
        assert max_output_tokens == 32
        return "YES"

    grader = NativeGrader(judge_model="test", beam=SimpleNamespace(evaluate=evaluate))
    grade = grader.score(sample, "x then y", invoke)
    assert grade["metric"] == "tau_norm"
    assert grade["value"] == 0.5
    assert grade["details"]["final_score"] == 0.25

    def over_limit(category, rubric, prediction, question, invoke):
        for _ in range(140):
            invoke("equivalence", [{"role": "user", "content": "same event?"}])

    grader.beam = SimpleNamespace(evaluate=over_limit)
    grade = grader.score(sample, "x then y", invoke)
    assert grade["status"] == "unjudged"
    assert grade["value"] is None
    assert grade["judge_calls"] == 128


def test_normalize_mab_prediction_strips_icl_label_prefix_and_detective_json():
    assert normalize_mab_prediction("icl_banking77", "label: 42\nBecause card lost") == "42"
    assert normalize_mab_prediction("icl_nlu", "Label: 17") == "17"
    assert (
        normalize_mab_prediction(
            "detective_qa",
            '{"reasoning": "The butler was absent", "answer": "B. The butler"}',
        )
        == "B. The butler"
    )
    # Non-ICL sources remain untouched
    assert normalize_mab_prediction("factconsolidation_sh_6k", "label: keep me") == "label: keep me"
