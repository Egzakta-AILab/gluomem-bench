import hashlib
import json

import pytest

from gluomem_bench.optimization.multitask_outcomes import (
    load_outcomes,
    make_grade_request,
    parse_binary_grade,
)


def test_episodic_outcomes_bind_questions_and_keep_missing_distinct(tmp_path):
    questions = [
        {"id": "q1", "category": "multi-session"},
        {"id": "q2_abs", "category": "abstention"},
        {"id": "q3", "category": "single-session-user"},
    ]
    source = b"\n".join(json.dumps(row).encode() for row in questions)
    (tmp_path / "inputs.jsonl").write_bytes(source)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": "longmemeval_s",
                "sha256": "dataset",
                "inputs_sha256": hashlib.sha256(source).hexdigest(),
                "n": 3,
            }
        )
    )
    first = tmp_path / "scores" / "0"
    first.mkdir(parents=True)
    (first / "result.json").write_text(json.dumps({"id": "q1", "status": "scored", "score": 0}))
    second = tmp_path / "scores" / "1"
    second.mkdir()
    (second / "result.json").write_text(json.dumps({"id": "q2_abs", "status": "failed"}))

    rows = load_outcomes(tmp_path, benchmark="longmemeval_s")
    assert [(row.example_id, row.status, row.value) for row in rows] == [
        ("q1", "scored", 0.0),
        ("q2_abs", "failed", None),
        ("q3", "missing", None),
    ]
    assert rows[1].task_type == "abstention"
    assert all(row.user_id is None for row in rows)

    (first / "result.json").write_text(json.dumps({"id": "q2_abs", "status": "scored", "score": 0}))
    with pytest.raises(ValueError, match="planned question"):
        load_outcomes(tmp_path, benchmark="longmemeval_s")


def test_semantic_grader_preserves_strict_verdicts():
    prompt = make_grade_request(
        benchmark="locomo",
        question="When?",
        reference="Yesterday",
        prediction="today",
        task_type="temporal",
        example_id="conv-1:qa:1",
    )
    assert json.loads(prompt.split("\n", 1)[1]) == {
        "question": "When?",
        "reference": "Yesterday",
        "prediction": "today",
    }
    assert [parse_binary_grade(value) for value in (" YES ", "no", "not yes", "")] == [
        1.0,
        0.0,
        None,
        None,
    ]


def test_beam_replays_fractional_judge_score_and_preserves_missing_ordering(tmp_path, monkeypatch):
    from gluomem_bench.bench import beam_scoring

    plan = [
        {
            "case_id": "beam-q1",
            "conversation_id": "beam-h",
            "system": "gluomem",
            "storage_split": "100K",
            "category": "information_extraction",
        },
        {
            "case_id": "beam-q2",
            "conversation_id": "beam-h",
            "system": "gluomem",
            "storage_split": "100K",
            "category": "event_ordering",
        },
    ]
    profile = {"model": "recorded-judge"}
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    predictions = [
        {
            "sample": {"id": "beam-q1"},
            "prediction": {"answer": "some content"},
            "scoring": {
                "case": dict(plan[0], llm_response="some content"),
                "judge_profile": profile,
                "report_score": 0.0,
            },
        }
    ]
    (tmp_path / "predictions.json").write_text(json.dumps(predictions))

    monkeypatch.setattr(beam_scoring, "rescore", lambda bundle: {"report_score": 0.5})
    rows = load_outcomes(tmp_path, benchmark="beam")

    assert [(row.metric, row.value, row.status) for row in rows] == [
        ("llm_judge_score", 0.5, "scored"),
        ("tau_norm", None, "missing"),
    ]


def test_mab_source_controls_native_metric_and_not_applicable_status(tmp_path):
    from gluomem_bench.bench.mab_suite import CODE_REVISION

    (tmp_path / "protocol.json").write_text(
        json.dumps(
            {
                "evidence_kind": "native-tasks-adapted-document-ingestion",
                "system": "full_context",
                "protocol": "mab-native-task-document-campaign@v1",
            }
        )
    )
    (tmp_path / "profile.json").write_text(json.dumps({"model": "recorded-judge"}))
    cases = [
        {
            "source_id": f"native-{index}",
            "source": "infbench_sum_eng_shots2",
            "sample": {"id": f"mab-{index}", "conv_id": "mab-h"},
        }
        for index in range(2)
    ]
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    predictions = [
        {
            "case_id": "mab-0",
            "source_id": "native-0",
            "score": {
                "case_id": "mab-0",
                "source": "infbench_sum_eng_shots2",
                "metric": "llm_summary_f1",
                "value": 0.3,
                "scorer_revision": CODE_REVISION,
            },
        },
        {"case_id": "mab-1", "source_id": "native-1", "status": "not_applicable"},
    ]
    predictions_path = tmp_path / "predictions.json"
    predictions_path.write_text(json.dumps(predictions))
    rows = load_outcomes(tmp_path, benchmark="mab")

    assert [(row.metric, row.value, row.status) for row in rows] == [
        ("llm_summary_f1", 0.3, "scored"),
        ("llm_summary_f1", None, "not_applicable"),
    ]
    predictions[0]["score"]["metric"] = "exact_match"
    predictions_path.write_text(json.dumps(predictions))
    with pytest.raises(ValueError, match="pinned native metric"):
        load_outcomes(tmp_path, benchmark="mab")
