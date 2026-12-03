"""Answer validation of product semantic packets and hash-verifiable archived controls."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from gluomem_bench.bench.suite_campaign import reader_messages

from . import campaign, decision_reader
from . import compact_sdk_comparison as sdk
from . import compact_semantic_bridge as semantic
from . import compact_write_card_answers as archived
from . import scale_native_bridge as bridge
from . import scale_native_replay as native
from .chrono_reader import read_json, rows, sha
from .scaled_campaign_report import _meter_rows

OUT = sdk.OUT.parent / "semantic-product"
PRIVATE = sdk.OUT.parents[2].parent / "tmp/compact-semantic-product"
RUN = "dec03-compact-semantic-product-v1"
CAP = 700_000
ARMS = {"product_semantic_2048": 2048, "product_semantic_4096": 4096}


def offline_bridge_controls(roster, reuse, traces, controls):
    plan, jobs, _, _ = semantic.settled()
    grades = {r["request"]: r for r in rows(semantic.OUT / "grades.jsonl")}
    result = read_json(semantic.OUT / "results.json")
    if result["dispatch_sha"] != sha(plan) or grades.keys() != jobs.keys():
        raise ValueError("Previous semantic bridge dispatch and outcome roster differ")
    old_run = bridge.RUN
    bridge.RUN = semantic.RUN
    try:
        previous_audit = bridge.audit_reader_receipts(jobs)
    finally:
        bridge.RUN = old_run
    if previous_audit != result["receipt_audit"]:
        raise ValueError("Previous semantic bridge reader receipts changed")
    fees = defaultdict(list)
    for receipt in _meter_rows(campaign.DEFAULT_LEDGER, (semantic.RUN,)):
        if receipt["actual"] is not None:
            fees[receipt["candidate_hash"]].append(receipt)
    for row in plan["entries"]:
        request, ident = row["request"], row["id"]
        if row["origin"] == "new":
            sample, messages = jobs[request]
            grade = grades[request]
            accounted = fees[sdk.receipt_key(request)]
            if (
                roster[ident].reader_question != sample.reader_question
                or sha(messages) != row["reader_sha"]
                or (grade["score"] is not None and len(accounted) != 2)
            ):
                raise ValueError("Previous bridge payload or settled costs differ")
            traces[request] = (grade, accounted)
        if traces[request][0]["score"] is not None:
            reuse.setdefault((ident, row["reader_sha"]), request)
        controls[row["group"]].append(row)


def freeze_dispatch():
    packet_freeze = read_json(OUT / "packet-freeze.json")
    packets = read_json(PRIVATE / "packets.json")
    if (
        packet_freeze["packet_hash"] != sha(packets)
        or packet_freeze["all_witnesses_eligible"] is not True
    ):
        raise ValueError("Product packets lack exact eligible-source proof")
    roster, matched, traces, controls = semantic.controls_and_roster()
    offline_bridge_controls(roster, matched, traces, controls)
    actual = {(item["id"], item["arm"]) for item in packets}
    if len(actual) != len(packets) or actual != {(ident, arm) for ident in roster for arm in ARMS}:
        raise ValueError("Expected every approved SDK request and both semantic caps")
    plan, jobs, reader_keys = [], {}, {}
    for item in packets:
        ident, arm, text = item["id"], item["arm"], item["text"]
        sample = roster[ident]
        if (
            sha(text) != item["packet_sha"]
            or len(text.encode()) != item["bytes"]
            or item["bytes"] > ARMS[arm]
            or sample.conv_id != item["group"]
        ):
            raise ValueError("Eligible packet exceeded its frozen roster or evidence cap")
        payload = reader_messages(sample.reader_question, text)
        reader_key = (ident, sha(payload))
        if reader_key in matched:
            request, origin = matched[reader_key], "settled_exact"
        elif reader_key in reader_keys:
            request, origin = reader_keys[reader_key], "same_phase_exact"
        else:
            request, origin = sha([RUN, ident, payload]), "new"
            jobs[request], reader_keys[reader_key] = (sample, payload), request
        plan.append(
            {k: v for k, v in item.items() if k != "text"}
            | {
                "reader_sha": reader_key[1],
                "request": request,
                "origin": origin,
                "category": sample.category_name,
            }
        )
    lock = {
        "entries": plan,
        "packet_freeze": sha(packet_freeze),
        "source": decision_reader.digest_file(Path(__file__)),
        "judge": sha(native.JUDGE),
        "reader_output": 512,
        "judge_output": 256,
        "cap": CAP,
        "model": campaign.STUDENT,
        "collection": "deny",
        "new_reader_jobs": len(jobs),
    }
    sdk.frozen(OUT / "dispatch.json", lock)
    return lock, jobs, traces, controls


def summarize(plan, jobs, traces, controls):
    paid = defaultdict(list)
    for receipt in _meter_rows(campaign.DEFAULT_LEDGER, (RUN,)):
        paid[receipt["candidate_hash"]].append(receipt)
    local = {r["request"]: r for r in rows(OUT / "grades.jsonl")}
    if local.keys() != jobs.keys():
        raise ValueError("Product semantic answer jobs have outstanding rows")
    traces.update({sig: (grade, paid[sdk.receipt_key(sig)]) for sig, grade in local.items()})
    receipt_audit = bridge.audit_reader_receipts(jobs) if jobs else {"metered_readers": 0}
    measured_lookup = {
        (row["group"], row["id"], row["arm"]): row
        for row in read_json(OUT / "control-latencies.json")
    }
    results, all_rows = {}, []
    for group in semantic.GROUPS:
        partitions = defaultdict(list)
        for row in controls[group] + plan["entries"]:
            if row.get("group", group) == group:
                control = measured_lookup.get((group, row["id"], row["arm"]))
                if control is not None:
                    if row["packet_sha"] != control["packet_sha"]:
                        raise ValueError("Paired control timing came from a different packet")
                    row = row | {"lookup_latency_ms": control["lookup_latency_ms"]}
                partitions[row["arm"]].append(row)
        data, stats = {}, {}
        for arm, records in partitions.items():
            data[arm], stats[arm] = archived.metrics(records, traces)
            all_rows.extend({"group": group, "arm": arm, **row} for row in data[arm].values())
        comparisons = {
            arm: {
                other: archived.compare(data[arm], stats[arm], values, stats[other])
                for other, values in data.items()
                if other != arm
            }
            for arm in ARMS
        }
        results[group] = {"arms": stats, "compared": comparisons}
    campaign.write_json(OUT / "scores.json", all_rows)
    campaign.write_json(
        OUT / "results.json",
        {
            "groups": results,
            "new_requests": len(jobs),
            "receipt_audit": receipt_audit,
            "dispatch_sha": sha(plan),
            "reuse": dict(Counter(row["origin"] for row in plan["entries"])),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "live", "report"))
    args = parser.parse_args()
    plan, jobs, traces, controls = freeze_dispatch()
    if args.phase == "freeze":
        return
    native.OUT, native.RUN, native.CAP = OUT, RUN, CAP
    bridge.RUN = RUN
    if args.phase == "live" and jobs:
        try:
            native.acquire(plan, jobs)
        finally:
            campaign.write_json(
                OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
            )
    summarize(plan, jobs, traces, controls)


if __name__ == "__main__":
    main()
