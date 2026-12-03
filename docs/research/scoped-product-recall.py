"""Compare existing GluoMem recall controls on invented chronological histories."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import AppConfig
from gluomem.context.source_evidence import expand_source_context, render_source_context
from gluomem.context.working_memory import estimate_tokens
from gluomem.embedding.providers import MockEmbedder
from gluomem.search.sources import format_source_evidence
from gluomem.storage.scope import MemoryScope


@dataclass(frozen=True)
class History:
    topic: str
    first: str
    corrected: str


READER_QUESTIONS = {
    "glass kiln": ("Who delivered the glass kiln?", "Mira", "Ren"),
    "harbor permit": ("Who signed the harbor permit?", "Ada", "Ivo"),
    "train voucher": ("How much did the train voucher cost?", "17 euros", "21 euros"),
    "roof inspection": ("What day is the roof inspection?", "Tuesday", "Friday"),
    "orchard samples": ("Which bin is for the orchard samples?", "bin A", "bin C"),
    "gallery lighting": ("Who is the vendor for the gallery lighting?", "Elm", "Ash"),
}


HISTORIES = (
    History("glass kiln", "Mira delivered the glass kiln.", "Ren delivered the glass kiln."),
    History("harbor permit", "Ada signed the harbor permit.", "Ivo signed the harbor permit."),
    History(
        "train voucher", "The train voucher cost 17 euros.", "The train voucher cost 21 euros."
    ),
    History("roof inspection", "The roof inspection is Tuesday.", "The roof inspection is Friday."),
    History(
        "orchard samples",
        "Store the orchard samples in bin A.",
        "Store the orchard samples in bin C.",
    ),
    History(
        "gallery lighting",
        "The gallery lighting vendor is Elm.",
        "The gallery lighting vendor is Ash.",
    ),
)
PRIMARY = MemoryScope("cooperative", "reader", "operations")
OTHER_SCOPES = (
    MemoryScope("separate-tenant", "reader", "operations"),
    MemoryScope("cooperative", "separate-reader", "operations"),
    MemoryScope("cooperative", "reader", "separate-namespace"),
)
ARMS = {"default_k_10": 10, "candidate_k_8": 8, "stress_k_3": 3, "stress_k_1": 1}
ANSWER_REF = "meeting:source"
OUTSIDE_WINDOW = "The record for {topic} is from December."
WRONG_SCOPE = "Confidential alternate record for {topic}."


def write(client, event_id, day, content, *, ref=None, revision=1, scope=PRIMARY):
    return client.ingest_event(
        event_id=event_id,
        source_ref=ref or event_id,
        source_type="chat_turn",
        event_time=day,
        created_at=day,
        revision=revision,
        scope=scope,
        messages=[
            {
                "message_id": "said",
                "role": "user",
                "participant_id": "notetaker",
                "content": content,
                "timestamp": day,
            }
        ],
    )


def read(client, history, k, *, expected, revision, reader_case=None):
    response = client.recall(
        f"What is the confirmed record for {history.topic}?",
        k=k,
        include_sources=True,
        scope=PRIMARY,
        since="2025-01-01",
        until="2025-01-31",
        now_iso="2025-01-31",
    )
    sources = [(hit, source) for hit in response.hits for source in hit.sources]
    render = "\n".join(
        format_source_evidence(source, event_time=hit.frame.event_time) for hit, source in sources
    )
    if reader_case is not None and k in (10, 8):
        compact = render_source_context((source, hit.frame.event_time) for hit, source in sources)
        assert expand_source_context(compact) == render
        if k == 10:
            reader_case.update(baseline_context=render, compact_context=compact)
        else:
            reader_case.update(k8_context=render, compact_k8_context=compact)
    payload = response.model_dump_json(exclude={"latency_ms"})
    matches = [
        rank
        for rank, hit in enumerate(response.hits, start=1)
        for source in hit.sources
        if (
            source.event_id,
            source.revision,
            source.source_ref,
            source.message_id,
            source.message_role,
            source.participant_id,
            source.observed_at,
            source.verbatim_span,
        )
        == (
            "verified",
            revision,
            ANSWER_REF,
            "said",
            "user",
            "notetaker",
            hit.frame.event_time,
            expected,
        )
    ]
    return {
        "source_rank": min(matches, default=None),
        "served_hits": len(response.hits),
        "served_sources": len(sources),
        "sdk_payload_token_estimate": estimate_tokens(payload),
        "rendered_source_token_estimate": estimate_tokens(render),
        "scope_isolated": WRONG_SCOPE.format(topic=history.topic) not in payload
        and all(source.source_ref != "private:record" for _, source in sources),
        "window_respected": OUTSIDE_WINDOW.format(topic=history.topic) not in payload,
        "stale_witness_absent": revision == 1
        or all(source.verbatim_span != history.first for _, source in sources),
        "stale_frame_text_absent": revision == 1 or history.first not in payload,
        "retracted_source_absent": revision != 3
        or all(text not in payload for text in (history.first, history.corrected, ANSWER_REF)),
    }


def explicit_correction_control(client, history):
    scope = MemoryScope("cooperative", "reader", "frame-correction-control")
    original = write(client, "original", "2025-01-08", history.first, scope=scope).frames[0]
    correction = client.correct_memory(
        original.id, history.corrected, retain_history=True, event_time="2025-01-15", scope=scope
    )
    current = correction.replacement_frame
    recall = client.recall(history.topic, include_sources=True, scope=scope)
    current_source = client.expand_source(frame_id=current.id, scope=scope)
    lineage = client.expand_source(frame_id=current.id, include_history=True, scope=scope)
    controls = {
        "current_frame_returned": any(hit.frame.id == current.id for hit in recall.hits),
        "old_text_absent_from_current_recall": history.first not in recall.model_dump_json(),
        "old_text_absent_from_default_drilldown": history.first
        not in current_source.model_dump_json(),
        "old_source_present_in_explicit_history": any(
            entry["id"] == original.id
            and entry["status"] == "superseded"
            and any(source["verbatim_span"] == history.first for source in entry["sources"])
            for entry in lineage.version_lineage
        ),
    }
    assert all(controls.values()), controls
    return controls


def independent_witness_control(client, history):
    scope = MemoryScope("cooperative", "reader", "independent-witness-control")
    original = write(client, "first", "2025-01-08", history.first, scope=scope).frames[0]
    corroboration = write(client, "second", "2025-01-09", history.first, scope=scope).frames[0]
    assert original.id == corroboration.id
    write(client, "first", "2025-01-15", history.corrected, scope=scope, revision=2)
    response = client.recall(history.topic, include_sources=True, scope=scope)
    hit = next(hit for hit in response.hits if hit.frame.id == original.id)
    [witness] = hit.sources
    assert (witness.event_id, witness.revision, witness.verbatim_span) == (
        "second",
        1,
        history.first,
    )
    return True


def replay(path, history, *, reader_output=None):
    cfg = AppConfig(dspy={"model": "deepseek-flash"})
    rows = []
    with EmbeddedMemoryClient.open(
        path, cfg=cfg, embedder=MockEmbedder(), extractors=None, reranker=None
    ) as client:
        write(client, "outside-window", "2024-12-22", OUTSIDE_WINDOW.format(topic=history.topic))
        for scope in OTHER_SCOPES:
            write(
                client,
                "verified",
                "2025-01-01",
                WRONG_SCOPE.format(topic=history.topic),
                ref="private:record",
                scope=scope,
            )
            control = client.recall(history.topic, include_sources=True, scope=scope)
            assert any(
                source.source_ref == "private:record"
                for hit in control.hits
                for source in hit.sources
            )
        control = client.recall(
            history.topic, include_sources=True, scope=PRIMARY, until="2024-12-31"
        )
        assert any(
            source.event_id == "outside-window" for hit in control.hits for source in hit.sources
        )
        for index in range(4):
            write(
                client,
                f"administration-{index}",
                f"2025-01-0{index + 1}",
                f"Administrative note {index} for {history.topic}. A routine internal review "
                "tracks scheduling, paperwork, and facility communications.",
            )
        write(client, "verified", "2025-01-08", history.first, ref=ANSWER_REF)
        for index in range(4):
            write(
                client,
                f"checklist-{index}",
                f"2025-01-1{index}",
                f"What is the confirmed record for {history.topic}? Follow-up {index} "
                "asks the coordinator to review the checklist and report next week.",
            )

        def record(checkpoint, expected, revision):
            reader_case = None
            if reader_output is not None:
                question, original_answer, revised_answer = READER_QUESTIONS[history.topic]
                reader_case = {
                    "case_id": f"{history.topic.replace(' ', '-')}-{checkpoint}",
                    "question": question,
                    "reference_answer": (original_answer, revised_answer, None)[revision - 1],
                }
            for arm, k in ARMS.items():
                rows.append(
                    {
                        "history": history.topic,
                        "checkpoint": checkpoint,
                        "arm": arm,
                        **read(
                            client,
                            history,
                            k,
                            expected=expected,
                            revision=revision,
                            reader_case=reader_case,
                        ),
                    }
                )
            if reader_case is not None:
                reader_output.append(reader_case)

        record("original", history.first, 1)
        write(client, "verified", "2025-01-15", history.corrected, ref=ANSWER_REF, revision=2)
        record("revised", history.corrected, 2)
        client.retract_source(ANSWER_REF, scope=PRIMARY)
        record("retracted", None, 3)
        correction_controls = explicit_correction_control(client, history)
        correction_controls["independent_witness_survives_other_source_revision"] = (
            independent_witness_control(client, history)
        )
    return rows, correction_controls


def reader_cases() -> list[dict[str, str | None]]:
    """Return invented questions, exact contexts, and references (null after retraction)."""
    cases: list[dict[str, str | None]] = []
    with TemporaryDirectory(prefix="gluomem-reader-cases-") as directory:
        for index, history in enumerate(HISTORIES):
            replay(Path(directory) / f"{index}.mind", history, reader_output=cases)
    return cases


def compact_measurements(cases):
    rows = []
    for case in cases:
        standard, compact = case["baseline_context"], case["compact_context"]
        rows.append(
            {
                "case_id": case["case_id"],
                "retracted": case["reference_answer"] is None,
                "round_trip_exact": expand_source_context(compact) == standard,
                "standard_bytes": len(standard.encode("utf-8")),
                "compact_bytes": len(compact.encode("utf-8")),
                "standard_token_estimate": estimate_tokens(standard),
                "compact_token_estimate": estimate_tokens(compact),
            }
        )
    metrics = (
        "standard_bytes",
        "compact_bytes",
        "standard_token_estimate",
        "compact_token_estimate",
    )
    summary = {}
    for name, cohort in (
        ("original_and_revised", [row for row in rows if not row["retracted"]]),
        ("retracted", [row for row in rows if row["retracted"]]),
        ("all_reads", rows),
    ):
        summary[name] = {
            "reads": len(cohort),
            "round_trip_exact": sum(row["round_trip_exact"] for row in cohort),
            **{metric: sum(row[metric] for row in cohort) for metric in metrics},
        }
    assert all(row["round_trip_exact"] for row in rows)
    return {"request_k": 10, "summary": summary, "reads": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact-output", type=Path)
    args = parser.parse_args()
    cases = [] if args.compact_output else None
    with TemporaryDirectory(prefix="gluomem-scoped-recall-") as directory:
        results = {
            history.topic: replay(Path(directory) / f"{index}.mind", history, reader_output=cases)
            for index, history in enumerate(HISTORIES)
        }
    rows = [row for reads, _ in results.values() for row in reads]
    guards = (
        "scope_isolated",
        "window_respected",
        "stale_witness_absent",
        "retracted_source_absent",
    )
    summary = {}
    for arm, k in ARMS.items():
        arms = [row for row in rows if row["arm"] == arm]
        eligible = [row for row in arms if row["checkpoint"] != "retracted"]
        summary[arm] = {
            "request_k": k,
            "verified_source_success": sum(r["source_rank"] is not None for r in eligible),
            "eligible_reads": len(eligible),
            "guards_passed": sum(all(row[guard] for guard in guards) for row in arms),
            "guard_reads": len(arms),
            "revised_reads_with_old_frame_text": sum(
                not row["stale_frame_text_absent"] for row in arms if row["checkpoint"] == "revised"
            ),
            **{
                key: sum(row[key] for row in eligible)
                for key in ("sdk_payload_token_estimate", "rendered_source_token_estimate")
            },
        }
    report = {
        "protocol": {
            "entry_points": [
                "EmbeddedMemoryClient.ingest_event",
                "EmbeddedMemoryClient.recall",
                "EmbeddedMemoryClient.retract_source",
                "EmbeddedMemoryClient.correct_memory",
                "EmbeddedMemoryClient.expand_source",
            ],
            "embedding": "MockEmbedder",
            "extraction": "local fallback",
            "response_estimator": "ceil(UTF-8 bytes / 4), excluding latency_ms",
            "source_estimator": "same estimator on newline-joined product source renderings",
            "token_totals_include": ["original", "revised"],
        },
        "summary": summary,
        "reads": rows,
        "explicit_correction_controls": {
            topic: controls for topic, (_, controls) in results.items()
        },
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert all(s["guard_reads"] == s["guards_passed"] for s in summary.values())
    assert summary["candidate_k_8"]["verified_source_success"] == len(HISTORIES) * 2
    assert (
        summary["candidate_k_8"]["sdk_payload_token_estimate"]
        < summary["default_k_10"]["sdk_payload_token_estimate"]
    )
    if args.compact_output is not None:
        report = compact_measurements(cases)
        args.compact_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
