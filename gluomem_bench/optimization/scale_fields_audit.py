"""Audit holdout witness provenance and coverage without new hosted calls."""

import json
from collections import Counter, defaultdict
from datetime import UTC, datetime

from . import campaign, decision_reader, scale_fields as policy
from . import scale_fields_run as runner
from . import scale_fields_transfer as transfer
from .chrono_reader import sha


def event_clock(value):
    timestamp = datetime.fromisoformat(value)
    return timestamp.astimezone(UTC).replace(tzinfo=None) if timestamp.tzinfo else timestamp


def correction_map(corpus, packets):
    """Join SDK-generated correction IDs to fixture versions using unique exact text/time."""
    aliases = {}
    for history in corpus["histories"]:
        revisions = Counter()
        prior = defaultdict(list)
        for step in history["steps"]:
            if step["op"] in {"write", "correct"}:
                source = step["source"]
                revisions[source] += 1
                if step["op"] == "correct":
                    prior[step["text"], event_clock(step["time"])].append([source, revisions[source]])
            if step["op"] != "ask":
                continue
            ident = step["id"]
            case_aliases = {}
            for evidence in packets[ident]["evidence"]:
                source, revision = evidence["source"]
                if source.startswith("correction:") and revision == 1 and evidence["event_date"] != "unknown":
                    matches = prior.get((evidence["excerpt"], event_clock(evidence["event_date"])), [])
                    if len(matches) == 1:
                        case_aliases[source] = matches[0]
            aliases[ident] = case_aliases
    return aliases


def remap(origin, aliases):
    return origin if origin == "request" else aliases.get(origin[0], origin)


def correct_value(field, actual, expected):
    return bool(decision_reader.grade_answer(
        json.dumps({field: actual}), {"values": {field: expected}, "forbidden": []},
    )["correct_slots"])


def prior_versions(corpus):
    cases = {}
    for history in corpus["histories"]:
        versions = defaultdict(list)
        for step in history["steps"]:
            if step["op"] in {"write", "correct"}:
                versions[step["source"]].append(step["text"])
            elif step["op"] == "ask":
                cases[step["id"]] = {origin: tuple(texts) for origin, texts in versions.items()}
    return cases


def stale_fields(values, label, versions):
    counts = Counter()
    for field, expected in label.get("field_witness_revisions", {}).items():
        result = values.get(field)
        if not expected or not isinstance(result, str) or correct_value(field, result, label["values"][field]):
            continue
        older, newer = False, False
        for source, revision in expected.items():
            candidates = versions[source]
            older |= any(policy.literal_match(result, txt) for txt in candidates[:revision - 1])
            newer |= any(policy.literal_match(result, txt) for txt in candidates[revision:])
        counts["older_revision_field_fills"] += older
        counts["newer_revision_field_fills"] += newer
    return counts


def control_values(ident, ask, evidence, responses):
    payload = runner.action_reader.build_action_messages(
        ask["query"], argument_names=ask["fields"], evidence=evidence, compact=True,
        argument_enums=ask.get("argument_enums"),
    )
    _, values = policy.parse_answer(responses[sha([ident, payload])])
    return values if isinstance(values, dict) else {}


def main():
    place = runner.OUT / "holdout"
    corpus, asks, labels, _ = runner.read_case_data("holdout", place)
    packets = decision_reader.read(place / "packets.json")
    rows = decision_reader.read(place / "scores.json")
    aliases = correction_map(corpus, packets)
    withdrawals = runner.second.withdrawal_sources(corpus)
    versions = prior_versions(corpus)
    answers = {row["key"]: row["answer"] for row in decision_reader.read_rows(place / "controls/responses.jsonl")}
    expected_by_intent = defaultdict(Counter)
    alignment = Counter()
    stale = defaultdict(Counter)
    patched = []
    for row in rows:
        ident, arm = row["id"], row["arm"]
        item, packet, case_aliases = labels[ident], packets[ident], aliases[ident]
        before = item.get("field_witness_revisions", {})
        if arm in {"active_control", "gated_any"}:
            source_text = packet["mixed"]["packet"] if row["history_exposed"] else packet["base"]["control"]
            evidence = policy.parse_evidence(source_text)
            values = control_values(ident, asks[ident], source_text, answers)
        else:
            evidence = packet["evidence"]
            values = row["values"]
            citations = {field: remap(origin, case_aliases) for field, origin in row["citations"].items()}
            raw_scorable, raw_matching = transfer.citation_alignment(row["citations"], item)
            scorable, matching = transfer.citation_alignment(citations, item)
            alignment.update({"raw_scorable": raw_scorable, "raw_matching": raw_matching,
                              "scorable": scorable, "matching": matching})
            for field, origin in citations.items():
                if correct_value(field, values.get(field), item["values"].get(field)):
                    alignment["correct_values_with_citation"] += 1
                    alignment["correct_values_with_aligned_citation"] += transfer.citation_alignment(
                        {field: origin}, item,
                    )[1]
            row = row | {"scorable_citations": scorable, "matching_citations": matching,
                         "canonical_citations": citations}
        wrong_revisions = stale_fields(values, item, versions[ident])
        stale[arm].update(wrong_revisions)
        shown = [remap(source["source"], case_aliases) for source in evidence]
        exposure = sum(source in withdrawals[ident] for source, _ in shown)
        if arm not in {"active_control", "gated_any"}:
            coverage = expected_by_intent[item["temporal_intent"]]
            for expected in before.values():
                if expected:
                    coverage["total"] += 1
                    coverage["in_packet"] += any(expected.get(source) == revision for source, revision in shown)
        patched.append(row | {"withheld_exposures": exposure, **wrong_revisions})
    usage = {}
    for folder in (place, runner.OUT / "dev", runner.OUT / "dev-ablation", runner.OUT / "dev-safety"):
        for path in sorted(folder.glob("usage-*.json")):
            usage[path.stem] = decision_reader.read(path)["run"]["student"]
    usage["failed_dns"] = decision_reader.read(
        runner.OUT / "dev/failed-dns/usage-dev.json",
    )["run"]["student"]
    campaign.write_json(place / "audited-scores.json", patched)
    campaign.write_json(place / "audit.json", {
        "cases": len(asks), "histories": len(corpus["histories"]),
        "correction_source_aliases": len({native for mapping in aliases.values() for native in mapping}),
        "per_case_correction_aliases": sum(map(len, aliases.values())),
        "coverage_by_intent": dict(expected_by_intent), "citation_alignment": dict(alignment),
        "wrong_revision_fields_by_arm": dict(stale),
        "arm_summary": runner.report(patched), "new_usage_by_run": usage,
    })


if __name__ == "__main__":
    main()
