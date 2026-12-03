import json

import pytest

from gluomem_bench.optimization.evaluation import RetrievalPolicy, load_workload
from gluomem_bench.optimization.reader_audit import audit_reader_rows, build_review_packets
from gluomem_bench.optimization.reader_probe import run_reader_probe


def probe_with_source_claim():
    case = load_workload("dev")[0]
    conditions = ("incumbent", "selected", "raw_source_archive", "no_memory")
    traces, captures = [], []

    def student(messages, *, max_output_tokens):
        context = json.loads(messages[1]["content"])
        sources = context["sources"]
        claims = [{"text": sources[0]["text"], "citations": ["unknown"]}] if sources else []
        answer = json.dumps({"mode": "grounded" if claims else "abstain", "claims": claims})
        captures.append(
            {
                "case": f"ordinary/{conditions[len(captures)]}/{case.case_id}",
                "context": context,
                "answer": answer,
            }
        )
        return answer

    run_reader_probe(student, selected=RetrievalPolicy(), case_limit=1, on_trace=traces.append)
    return traces, captures


def test_structured_audit_keeps_candidate_and_answer_signals_distinct():
    rows, _ = probe_with_source_claim()
    report = audit_reader_rows(rows)
    assert report["observed_calls"] == len(rows)
    (archive,) = [item for item in report["failures"] if item["condition"] == "raw_source_archive"]
    assert "unknown_citations" in archive["signals"]
    assert "unsupported_attribution" in archive["signals"]
    assert "incomplete_strict_proposition_coverage" in archive["signals"]
    assert "approved_sources_missing_from_candidates" not in archive["signals"]
    (absent,) = [item for item in report["failures"] if item["condition"] == "no_memory"]
    assert "reader_mode_differs" in absent["signals"]
    assert "approved_sources_missing_from_candidates" in absent["signals"]
    assert "no_sources_provided" in absent["signals"]


def test_review_packets_keep_visible_answer_and_separate_arm_labels():
    rows, captures = probe_with_source_claim()
    review = build_review_packets(rows, captures)
    assert review["trace_rows_without_capture"] == 0
    assert review["captures_without_trace"] == 0
    assert len(review["packets"]) == len(captures)
    assert review == build_review_packets(rows, reversed(captures))
    for packet in review["packets"]:
        capture = next(
            row for row in captures if row["case"] == review["index"][packet["review_id"]]
        )
        assert packet["reader_input"] == capture["context"]
        assert packet["reader_output_raw"] == capture["answer"]
        assert packet["expected_answer"]["propositions"]
        assert set(packet) == {"review_id", "reader_input", "reader_output_raw", "expected_answer"}

    assert build_review_packets(rows[:-1], captures)["captures_without_trace"] == 1
    assert build_review_packets(rows, captures[:-1])["trace_rows_without_capture"] == 1
    with pytest.raises(ValueError, match="does not agree"):
        build_review_packets(rows, [{**captures[0], "answer": "invalid"}])
