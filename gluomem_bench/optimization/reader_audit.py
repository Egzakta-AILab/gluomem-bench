"""Inspect strict reader results and optionally capture evidence for manual review.

Run python -m gluomem_bench.optimization.reader_audit PATH from the bench
checkout. PATH can be a reader-stage evaluations.jsonl or its result JSON.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from hashlib import sha256
from pathlib import Path

from .evaluation import load_workload, use_workload
from .reader_probe import _parse_answer


def audit_reader_rows(rows: Iterable[dict]) -> dict:
    """Summarize observed signals on failed cases without using answer text."""
    cohorts: dict[tuple[str, str, str], Counter] = {}
    failures = []
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        key = row["lane"], row["condition"], row["case_id"]
        if key in seen:
            raise ValueError(f"duplicate reader trace row {key!r}")
        seen.add(key)
        lane, condition, case_id = key
        mode = row["expected_mode"]
        objectives = row["objectives"]
        counts = cohorts.setdefault((lane, condition, mode), Counter())
        counts["calls"] += 1
        if objectives["task_success"] == 1:
            counts["strict_successes"] += 1
            continue

        signals = []
        if not row["valid_response"]:
            signals.append("invalid_response")
        else:
            if row["reader_mode"] != mode:
                signals.append("reader_mode_differs")
            if "unsupported_attribution" in row["gates"]:
                signals.append("unsupported_attribution")
            if row["unknown_citations"]:
                signals.append("unknown_citations")
        if mode == "grounded":
            if row["sources_provided"] == 0:
                signals.append("no_sources_provided")
            if objectives["source_candidate_recall"] < 1:
                signals.append("approved_sources_missing_from_candidates")
            if row["valid_response"] and objectives["proposition_recall"] < 1:
                signals.append("incomplete_strict_proposition_coverage")
        elif objectives["mode_accuracy"] == 0 and row["reader_mode"] == mode:
            signals.append("mode_matches_but_strict_mode_check_failed")
        counts["strict_failures"] += 1
        for signal in signals:
            counts[signal] += 1
        failures.append(
            {
                "lane": lane,
                "condition": condition,
                "case_id": case_id,
                "expected_mode": mode,
                "reader_mode": row["reader_mode"],
                "signals": signals,
                "gates": row["gates"],
                "claim_count": row["claims"],
                "strict_proposition_recall": objectives["proposition_recall"],
                "strict_citation_precision": objectives["citation_precision"],
                "source_candidate_recall": objectives["source_candidate_recall"],
            }
        )
    if not seen:
        raise ValueError("no reader trace rows found")
    return {
        "scope": "Rows observed in the input. In-progress traces can contain partial cohorts.",
        "limitations": [
            "These are overlapping signals from the strict evaluator.",
            "Source candidate recall measures candidates before evidence packing.",
            "Review the output and evidence to assess paraphrases and semantic grounding.",
        ],
        "observed_calls": len(seen),
        "cohorts": [
            {
                "lane": lane,
                "condition": condition,
                "expected_mode": mode,
                "calls": counts.pop("calls"),
                "strict_successes": counts.pop("strict_successes", 0),
                "strict_failures": counts.pop("strict_failures", 0),
                "failure_signal_counts": dict(sorted(counts.items())),
            }
            for (lane, condition, mode), counts in sorted(cohorts.items())
        ],
        "failures": failures,
    }


def build_review_packets(rows: Iterable[dict], captures: Iterable[dict]) -> dict:
    """Join successful or failed captures to traces, keeping arm labels out of review packets.

    The answer file may include an answer whose scoring trace is still pending.
    Labels and strict scores stay in the audit report rather than the review file.
    """
    cases = {case.case_id: case for case in load_workload("dev")}
    trace_by_key = {(row["lane"], row["condition"], row["case_id"]): row for row in rows}
    seen = set()
    packets = []
    index = {}
    # The capture file follows a fixed arm order. Reorder it before assigning IDs.
    for capture in sorted(captures, key=lambda item: sha256(item["case"].encode()).digest()):
        key = tuple(capture["case"].split("/", maxsplit=2))
        if len(key) != 3 or key[2] not in cases or key in seen:
            raise ValueError(f"invalid or duplicate reader capture {capture['case']!r}")
        seen.add(key)
        row = trace_by_key.get(key)
        if row is None:
            continue
        payload = capture["context"]
        case = cases[key[2]]
        if (
            payload["query"] != case.input.request
            or payload["personalization_allowed"] != case.input.personalization_allowed
            or row["expected_mode"] != case.expected.mode
        ):
            raise ValueError(f"reader case does not agree with dev fixture for {capture['case']!r}")
        refs = {source["ref"]: source["ref"] for source in payload["sources"]}
        raw = capture["answer"]
        # The strict parser validates the schema. The raw answer preserves the
        # exact opaque refs and is useful when the response fails parsing.
        try:
            mode, claims, unknown = _parse_answer(raw, refs)
        except (ValueError, RecursionError):
            mode, claims, unknown = "invalid", (), 0
        if (mode, len(claims), unknown) != (
            row["reader_mode"],
            row["claims"],
            row["unknown_citations"],
        ) or (len(payload["facts"]), len(payload["sources"])) != (
            row["facts_provided"],
            row["sources_provided"],
        ):
            raise ValueError(f"reader evidence does not agree with trace for {capture['case']!r}")
        review_id = f"review-{len(packets) + 1:04d}"
        index[review_id] = capture["case"]
        expected_answer = case.expected
        packets.append(
            {
                "review_id": review_id,
                "reader_input": payload,
                "reader_output_raw": raw,
                "expected_answer": {
                    "mode": expected_answer.mode,
                    "propositions": [p.text for p in expected_answer.propositions],
                },
            }
        )
    return {
        "packets": packets,
        "index": index,
        "trace_rows_without_capture": len(trace_by_key.keys() - seen),
        "captures_without_trace": len(seen - trace_by_key.keys()),
    }


def _load_rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix.lower() == ".jsonl":
            for line in stream:
                if line.strip():
                    yield json.loads(line)
            return
        for lane, conditions in json.load(stream)["lanes"].items():
            for condition, summary in conditions.items():
                for row in summary["cases"]:
                    yield {**row, "lane": lane, "condition": condition}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Reader evaluations.jsonl or result JSON")
    parser.add_argument("--answers", type=Path, help="Local reader-answers.jsonl captures")
    parser.add_argument("--review-out", type=Path, help="Write arm-blinded manual review packets")
    parser.add_argument("--workload", type=Path, help="Dev fixture directory used by the probe")
    args = parser.parse_args()
    if bool(args.answers) != bool(args.review_out):
        parser.error("--answers and --review-out must be used together")
    try:
        rows = list(_load_rows(args.path))
        report = audit_reader_rows(rows)
        if args.answers:
            with use_workload(args.workload):
                review = build_review_packets(rows, _load_rows(args.answers))
            with args.review_out.open("x", encoding="utf-8") as stream:
                json.dump(review.pop("packets"), stream, indent=2, ensure_ascii=False)
                stream.write("\n")
            report["manual_review"] = review
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(f"{args.path}: {error}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
