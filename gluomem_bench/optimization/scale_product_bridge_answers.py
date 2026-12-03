"""Answer original conv-44 questions from the opt-in SDK bridge packets."""

import argparse
import hashlib

from gluomem_bench.bench.suite_campaign import reader_messages

from . import campaign
from . import scale_native_bridge as bridge
from . import scale_native_replay as native
from .chrono_reader import read_json, rows, sha
from .scaled_campaign_report import _meter_rows

OUT = bridge.OUT.parent / "product-bridge"
CAP = 150_000
RUN = "dec03-scale-product-bridge-answers-v1"
PRODUCT_ARM = "native_character"
PACKETS = OUT / "packets.local.jsonl"
MATCH_ARMS = {
    "native": "gluomem",
    "source_character": "char_density",
    PRODUCT_ARM: "native_char_fusion",
}


def freeze():
    prior, bridge_jobs = bridge.freeze()
    prior_outcomes = {r["request"]: r for r in rows(bridge.OUT / "grades.jsonl")}
    receipt_audit = read_json(bridge.OUT / "result.json")
    if receipt_audit["plan_sha256"] != sha(prior) or receipt_audit["reader_receipt_audit"][
        "settled_readers"
    ] != len(bridge_jobs):
        raise ValueError("Previously metered bridge envelopes failed their published audit")
    bridge_rows = {(r["id"], r["arm"]): r for r in prior["entries"] if r["group"] == "conv-44"}
    ids = {ident for ident, _ in bridge_rows}
    integrity = read_json(OUT / "result.json")
    unified_freeze = read_json(bridge.unified_public.OUT / "freeze.json")
    if (
        integrity["history"] != "conv-44"
        or integrity["corpus_sha"] != unified_freeze["corpus_hash"]
        or integrity["exact_admitted_pages"] != 54
        or integrity["stored_source_rows"] != 54
        or not integrity["no_hosted_calls"]
        or not integrity["all_packets_within_byte_cap"]
        or not integrity["all_packet_lines_verified_against_admitted_input"]
    ):
        raise ValueError("SDK replay failed pinned source or packet integrity")
    local_receipts = {
        (r["id"], r["arm"]): (r["packet_sha"], r["bytes"])
        for r in integrity["fixture_packet_receipts"]
    }
    records = rows(PACKETS)
    if (
        len(ids) != 48
        or len(records) != len(ids) * len(MATCH_ARMS)
        or {(r["id"], r["arm"]) for r in records}
        != {(ident, arm) for ident in ids for arm in MATCH_ARMS}
    ):
        raise ValueError("SDK roster differs from the frozen 48-question conv-44 panel")
    jobs, all_rows, answered = {}, [], []
    for record in records:
        ident, arm = record["id"], record["arm"]
        text = record["text"]
        digest = sha(text)
        size = len(text.encode())
        if (
            digest != record["packet_sha"]
            or size > 4096
            or local_receipts.get((ident, arm)) != (digest, size)
        ):
            raise ValueError("SDK packet hash or evidence byte cap failed")
        compare = bridge_rows[ident, MATCH_ARMS[arm]]
        all_rows.append(
            {
                "id": ident,
                "arm": arm,
                "packet_bytes": size,
                "packet_sha": digest,
                "prior_arm": compare["arm"],
                "prior_packet_sha": compare["packet_sha"],
                "exact_packet_parity": compare["packet_sha"] == digest,
                "latency_ms": record.get("latency_ms"),
            }
        )
        if arm != PRODUCT_ARM:
            continue
        sample, _ = bridge_jobs[compare["request"]]
        messages = reader_messages(sample.reader_question, text)
        request = sha([ident, PRODUCT_ARM, messages])
        reusable = sorted(
            (
                prior_entry
                for (old_ident, _), prior_entry in bridge_rows.items()
                if old_ident == ident
                and bridge_jobs[prior_entry["request"]][1] == messages
                and prior_outcomes[prior_entry["request"]]["score"] is not None
            ),
            key=lambda row: row["arm"],
        )
        reuse = reusable[0]["request"] if reusable else None
        answered.append(
            {
                "id": ident,
                "request": request,
                "reuse": reuse,
                "reader_messages_sha": sha(messages),
                "category": sample.category_name,
                "packet_bytes": size,
                "packet_sha": digest,
            }
        )
        if reuse is None:
            jobs[request] = sample, messages
    plan = {
        "version": 1,
        "mode": PRODUCT_ARM,
        "history": "conv-44",
        "approved_questions": 48,
        "model": campaign.STUDENT,
        "data_collection": "deny",
        "max_evidence_bytes": 4096,
        "cap_microusd": CAP,
        "reader_tokens": prior["reader_tokens"],
        "judge_tokens": prior["judge_tokens"],
        "judge_sha": prior["judge_sha"],
        "bridge_freeze_sha": sha(prior),
        "local_product_packets_sha": bridge.file_sha(PACKETS),
        "offline_integrity_sha": bridge.file_sha(OUT / "result.json"),
        "packet_parity": all_rows,
        "reader_entries": answered,
        "unique_new_requests": len(jobs),
    }
    path = OUT / "answer-freeze.json"
    if path.exists() and read_json(path) != plan:
        raise ValueError("SDK answer freeze changed")
    if not path.exists():
        campaign.write_json(path, plan)
    return plan, jobs, bridge_rows, prior_outcomes


def report(plan, jobs, bridge_rows, prior_outcomes):
    new = {r["request"]: r for r in rows(OUT / "answer-dispatch/grades.jsonl")}
    if new.keys() != jobs.keys():
        raise ValueError("Complete the product answers before reporting")
    outcomes = {
        r["id"]: (prior_outcomes[r["reuse"]] if r["reuse"] else new[r["request"]])["score"]
        for r in plan["reader_entries"]
    }
    categories = {r["id"]: r["category"] for r in plan["reader_entries"]}
    parity = {
        arm: {
            "exact": sum(
                r["exact_packet_parity"] for r in plan["packet_parity"] if r["arm"] == arm
            ),
            "n": sum(r["arm"] == arm for r in plan["packet_parity"]),
            "sdk_lookup_p95_ms": native.p95(
                [
                    r["latency_ms"]
                    for r in plan["packet_parity"]
                    if r["arm"] == arm and r["latency_ms"] is not None
                ]
            ),
        }
        for arm in MATCH_ARMS
    }
    local_fees = _meter_rows(campaign.DEFAULT_LEDGER, (RUN,)) if new else []
    prior_fees = _meter_rows(campaign.DEFAULT_LEDGER, (bridge.RUN,))
    reused = {
        hashlib.sha256(r["reuse"].encode()).hexdigest()
        for r in plan["reader_entries"]
        if r["reuse"]
    }

    def fees(records):
        return {
            stage: {
                "calls": len(subset),
                "tokens_in": sum(r["prompt"] or 0 for r in subset),
                "tokens_out": sum(r["completion"] or 0 for r in subset),
                "cost_microusd": sum(r["actual"] or 0 for r in subset),
                "provider_p95_ms": native.p95(
                    [r["elapsed_ms"] for r in subset if r["elapsed_ms"] is not None]
                ),
            }
            for stage in ("answer", "grade")
            if (subset := [r for r in records if r["stage"] == f"scale-native.{stage}"])
        }

    comparison = {}
    for arm in sorted({arm for _, arm in bridge_rows}):
        comparator = {
            ident: prior_outcomes[entry["request"]]["score"]
            for (ident, old_arm), entry in bridge_rows.items()
            if old_arm == arm
        }
        comparison[arm] = {
            "correct": sum(score == 1 for score in comparator.values()),
            "paired": {
                label: bridge.bootstrap(
                    [
                        (score, comparator[ident])
                        for ident, score in outcomes.items()
                        if score is not None
                        and comparator[ident] is not None
                        and (label == "overall" or categories[ident] == label)
                    ]
                )
                for label in ("overall", *sorted(set(categories.values())))
            },
        }

    # Recompute the exact frozen reader transport envelope for any new SDK calls.
    prior_run = bridge.RUN
    bridge.RUN = RUN
    try:
        audit = (
            bridge.audit_reader_receipts(jobs)
            if new
            else {
                "expected_exact_requests": 0,
                "metered_readers": 0,
                "settled_readers": 0,
            }
        )
    finally:
        bridge.RUN = prior_run
    report = {
        "answer_plan_sha": sha(plan),
        "offline_integrity_sha": plan["offline_integrity_sha"],
        "completed": len(outcomes),
        "correct": sum(value == 1 for value in outcomes.values()),
        "ungraded": sum(value is None for value in outcomes.values()),
        "categories": {
            cat: {
                "n": sum(value == cat for value in categories.values()),
                "correct": sum(
                    value == 1 and categories[ident] == cat for ident, value in outcomes.items()
                ),
            }
            for cat in sorted(set(categories.values()))
        },
        "comparators": comparison,
        "packet_parity": parity,
        "new_dispatches": len(jobs),
        "reused": len(reused),
        "reader_receipt_audit": audit,
        "cost_and_usage_new": fees(local_fees),
        "cost_and_usage_effective_including_verified_reuse": fees(
            local_fees + [r for r in prior_fees if r["candidate_hash"] in reused]
        ),
        "actual_extra_cost_microusd": sum(r["actual"] or 0 for r in local_fees),
        "outstanding_microusd": sum(r["held"] for r in local_fees if r["actual"] is None),
    }
    campaign.write_json(OUT / "answer-result.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "acquire", "report"])
    args = parser.parse_args()
    plan, jobs, bridge_rows, prior_outcomes = freeze()
    if args.phase == "acquire" and jobs:
        native.OUT = OUT / "answer-dispatch"
        native.OUT.mkdir(exist_ok=True)
        native.RUN = RUN
        native.CAP = CAP
        native.acquire(plan, jobs)
    elif args.phase == "report":
        report(plan, jobs, bridge_rows, prior_outcomes)


if __name__ == "__main__":
    main()
