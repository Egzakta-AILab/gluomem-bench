"""Score the frozen repaired source-card lane against exact prior answer controls."""

import argparse
from collections import defaultdict

from gluomem_bench.bench.suite_campaign import reader_messages

from . import campaign
from . import compact_sdk_comparison as compact
from . import compact_write_card_answers as initial
from . import compact_write_card_repair as repair
from . import compact_write_cards as cards
from . import scale_native_bridge as bridge
from . import scale_native_replay as native
from .chrono_reader import read_json, rows, sha
from .scaled_campaign_report import _meter_rows

OUT = repair.OUT
RUN = "dec03-compact-write-card-repair-live-v1"
ARM = "repaired_write_time_cards"


def fees(run):
    result = defaultdict(list)
    for receipt in _meter_rows(campaign.DEFAULT_LEDGER, (run,)):
        result[receipt["candidate_hash"]].append(receipt)
    return result


def freeze():
    prior, jobs, traces, sdk, _ = initial.freeze()
    outcomes = read_json(initial.OUT / "answer-result.json")
    if outcomes["answer_freeze_sha"] != sha(prior) or outcomes["outstanding_microusd"]:
        raise ValueError("Initial card outcomes or outstanding costs are unresolved")
    cap = initial.CAP - outcomes["new_usd_micros"]
    if cap <= 0:
        raise ValueError("Shared card study budget exhausted")
    grades = {r["request"]: r for r in rows(initial.OUT / "answer-dispatch/grades.jsonl")}
    old_meter = fees(initial.RUN)
    _, archive, _, _, _ = initial.previous()
    for request, (sample, prompt) in jobs.items():
        grade = grades[request]
        receipts = old_meter[compact.receipt_key(request)]
        if grade["score"] is not None and (
            len(receipts) != 2 or any(r["actual"] is None for r in receipts)
        ):
            raise ValueError("Initial graded card outcome lacks exact settled receipts")
        if grade["score"] is not None:
            archive[(str(sample.id), sha(prompt))] = request
        traces[request] = grade, receipts
    roster = {str(s.id): s for s, _ in jobs.values()}
    if len(roster) != 198:
        raise ValueError("Unexpected distinct approved prior card request IDs")
    expected = read_json(OUT / "packet-freeze.json")
    summary = read_json(OUT / "write-summary.json")
    path = OUT / "packets.local.jsonl"
    if expected["packet_archive_sha256"] != bridge.file_sha(path) or expected[
        "write_summary_sha"
    ] != sha(summary):
        raise ValueError("Repaired card packet archive changed")
    receipts = {r["id"]: r for r in expected["packet_receipts"]}
    source = rows(path)
    if len(source) != 198 or {r["id"] for r in source} != roster.keys():
        raise ValueError("Repaired card roster differs from the approved source")
    new_jobs, entries = {}, []
    for row in source:
        ident, text = row["id"], row["text"]
        item = {k: v for k, v in row.items() if k != "text"}
        if (
            receipts[ident] != item
            or row["arm"] != initial.CARD
            or row["group"] != roster[ident].conv_id
            or row["packet_sha"] != sha(text)
            or len(text.encode()) != row["bytes"]
            or row["bytes"] > cards.MAX_BYTES
            or row["local_tokens"] > cards.TOKENS
        ):
            raise ValueError("Repaired evidence is outside verified source or cap")
        sample = roster[ident]
        messages = reader_messages(sample.reader_question, text)
        key = ident, sha(messages)
        if key in archive:
            request, origin = archive[key], "settled_exact"
        else:
            request, origin = sha(["repair", ident, messages]), "new"
            new_jobs[request] = sample, messages
        entries.append(
            item
            | {
                "arm": ARM,
                "request": request,
                "origin": origin,
                "reader_sha": key[1],
                "category": sample.category_name,
            }
        )
    plan = {
        "initial_answer_plan_sha": sha(prior),
        "initial_answer_result_sha": sha(outcomes),
        "repair_write_summary_sha": sha(summary),
        "packet_freeze_sha": sha(expected),
        "model": campaign.STUDENT,
        "data_collection": "deny",
        "judge_sha": sha(native.JUDGE),
        "max_evidence_bytes": cards.MAX_BYTES,
        "same_local_token_cap": cards.TOKENS,
        "initial_actual_microusd": outcomes["new_usd_micros"],
        "remaining_cap_microusd": cap,
        "new_requests": len(new_jobs),
        "entries": entries,
    }
    compact.frozen(OUT / "answer-freeze.json", plan)
    return plan, new_jobs, traces, prior, sdk


def report(plan, new_jobs, traces, prior, sdk):
    grades = {r["request"]: r for r in rows(OUT / "answer-dispatch/grades.jsonl")}
    if grades.keys() != new_jobs.keys():
        raise ValueError("Repaired answer panel incomplete")
    new_fees = fees(RUN) if grades else {}
    all_paid = [r for rs in new_fees.values() for r in rs]
    traces = traces | {
        request: (grade, new_fees[compact.receipt_key(request)])
        for request, grade in grades.items()
    }
    result = {}
    for group in cards.GROUPS:
        by_arm = {
            arm: [
                r
                for r in (plan["entries"] if arm == ARM else prior["entries"])
                if r["arm"] == arm and r["group"] == group
            ]
            for arm in (ARM, initial.CARD, initial.RAW)
        }
        by_arm["prior_sdk_4096"] = list(sdk[group].values())
        metrics = {arm: initial.metrics(records, traces) for arm, records in by_arm.items()}
        result[group] = {
            "arms": {arm: value[1] for arm, value in metrics.items()},
            "paired": {
                arm: initial.compare(*metrics[ARM], *value)
                for arm, value in metrics.items()
                if arm != ARM
            },
        }
    capture = bridge.RUN
    bridge.RUN = RUN
    try:
        audit = bridge.audit_reader_receipts(new_jobs) if new_jobs else None
    finally:
        bridge.RUN = capture
    new = sum(r["actual"] or 0 for r in all_paid)
    campaign.write_json(
        OUT / "answer-result.json",
        {
            "answer_plan_sha": sha(plan),
            "histories": result,
            "new_requests": len(new_jobs),
            "exact_frozen_provider_envelopes": audit,
            "new_provider_microusd": new,
            "total_card_study_provider_microusd": new + plan["initial_actual_microusd"],
            "new_usage": compact.usage(all_paid),
            "unsettled_microusd": sum(r["held"] for r in all_paid if r["actual"] is None),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "acquire", "report"))
    args = parser.parse_args()
    plan, new_jobs, traces, prior, sdk = freeze()
    if args.action == "acquire" and new_jobs:
        native.OUT = OUT / "answer-dispatch"
        native.OUT.mkdir(exist_ok=True)
        native.RUN, native.CAP = RUN, plan["remaining_cap_microusd"]
        native.acquire(plan, new_jobs)
    elif args.action == "report":
        report(plan, new_jobs, traces, prior, sdk)


if __name__ == "__main__":
    main()
