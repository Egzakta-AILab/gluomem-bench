"""Paired publication of the write-time card prototype and same-budget raw packets."""

import argparse
import math
from collections import defaultdict

from gluomem_bench.bench.suite_campaign import reader_messages

from . import campaign
from . import compact_sdk_comparison as compact
from . import compact_write_cards as cards
from . import scale_native_bridge as bridge
from . import scale_native_replay as native
from .chrono_reader import read_json, rows, sha
from .scaled_campaign_report import _meter_rows

OUT = cards.OUT
RUN = "dec03-compact-write-card-live-v1"
CAP = 800_000
CARD = "write_time_cards"
RAW = "token_matched_passages"


def previous():
    roster, controls, archive, traces = compact.history_data()
    sdk = defaultdict(dict)
    for phase, (group, _, _) in compact.PHASES.items():
        plan, jobs, _ = compact.phase_plan(phase)
        report = read_json(compact.OUT / f"{phase}-result.json")
        if report["freeze_sha"] != sha(plan):
            raise ValueError("SDK comparator freeze differs from the settled results")
        compact.meter_audit(phase, jobs)
        grades = {r["request"]: r for r in rows(compact.OUT / phase / "grades.jsonl")}
        fees = defaultdict(list)
        for r in _meter_rows(campaign.DEFAULT_LEDGER, (compact.run_name(phase),)):
            if r["actual"] is not None:
                fees[r["candidate_hash"]].append(r)
        for request, (sample, messages) in jobs.items():
            traces[request] = grades[request], fees[compact.receipt_key(request)]
            if grades[request]["score"] is not None:
                archive.setdefault((str(sample.id), sha(messages)), request)
        sdk[group] = {r["id"]: r for r in plan["entries"] if r["arm"] == "native_character"}
    return roster, archive, traces, sdk, controls


def freeze():
    roster, archive, traces, sdk, controls = previous()
    write_freeze = read_json(OUT / "write-freeze.json")
    write_summary = read_json(OUT / "write-summary.json")
    offline = read_json(OUT / "packet-freeze.json")
    path = OUT / "packets.local.jsonl"
    if (
        offline["packet_archive_sha256"] != bridge.file_sha(path)
        or offline["write_summary_sha"] != sha(write_summary)
        or write_summary["write_manifest_sha"] != sha(write_freeze)
    ):
        raise ValueError("Card input or packet hashes changed")
    entries = rows(path)
    checks = {(r["id"], r["arm"]): r for r in offline["packet_receipts"]}
    expected = {(i, arm) for i in roster for arm in (CARD, RAW)}
    if len(entries) != len(expected) or {(r["id"], r["arm"]) for r in entries} != expected:
        raise ValueError("Card roster differs from the approved 198 questions")
    jobs, dispatch, unique = {}, [], {}
    for row in sorted(entries, key=lambda r: (r["group"], r["id"], r["arm"])):
        ident, arm, text = row["id"], row["arm"], row["text"]
        item = {k: v for k, v in row.items() if k != "text"}
        if (
            item != checks[ident, arm]
            or sha(text) != row["packet_sha"]
            or len(text.encode()) != row["bytes"]
            or row["bytes"] > cards.MAX_BYTES
            or row["local_tokens"] > cards.TOKENS
            or roster[ident].conv_id != row["group"]
        ):
            raise ValueError("Card packet exceeds scope or frozen byte/token caps")
        sample = roster[ident]
        messages = reader_messages(sample.reader_question, text)
        key = ident, sha(messages)
        if key in archive:
            request, source = archive[key], "settled_exact"
        elif key in unique:
            request, source = unique[key], "same_phase_exact"
        else:
            request, source = sha([ident, messages]), "new"
            jobs[request], unique[key] = (sample, messages), request
        dispatch.append(
            item
            | {
                "request": request,
                "reader_sha": key[1],
                "origin": source,
                "category": sample.category_name,
            }
        )
    plan = {
        "cap_microusd": CAP,
        "model": campaign.STUDENT,
        "no_collection": True,
        "judge_hash": sha(native.JUDGE),
        "max_evidence_bytes": cards.MAX_BYTES,
        "matched_local_token_limit": cards.TOKENS,
        "write_freeze_sha": sha(write_freeze),
        "write_summary_sha": sha(write_summary),
        "packet_freeze_sha": sha(offline),
        "reader_tokens": 512,
        "judge_tokens": 256,
        "new_requests": len(jobs),
        "entries": dispatch,
        "scope": "Previously scored fixed histories; no reader feedback to card construction.",
    }
    compact.frozen(OUT / "answer-freeze.json", plan)
    return plan, jobs, traces, sdk, controls


def metrics(items, traces):
    by_id = {}
    for row in items:
        grade, receipt = traces[row.get("resolved_request", row["request"])]
        by_id[row["id"]] = row | {"score": grade["score"], "receipts": receipt}
    data = list(by_id.values())
    totals = {
        "questions": len(data),
        "correct": sum(x["score"] == 1 for x in data),
        "ungraded": sum(x["score"] is None for x in data),
        "local_evidence_tokens": sum(r.get("local_tokens", 0) for r in data),
        "evidence_bytes": sum(r["bytes"] for r in data),
        "card_lines": sum(r.get("card_lines", 0) for r in data),
        "has_cards": sum(r.get("card_lines", 0) > 0 for r in data),
        "effective_usage": compact.usage([r for x in data for r in x["receipts"]]),
        "lookup_p95_ms": native.p95(
            [
                latency
                for r in data
                if (latency := r.get("latency_ms", r.get("lookup_latency_ms"))) is not None
            ]
        ),
        "reused": sum(r.get("origin") == "settled_exact" for r in data),
        "deduped": sum(r.get("origin") == "same_phase_exact" for r in data),
        "categories": {
            cat: {"n": len(subset), "correct": sum(x["score"] == 1 for x in subset)}
            for cat in sorted({r["category"] for r in data})
            if (subset := [r for r in data if r["category"] == cat])
        },
    }
    return by_id, totals


def compare(data, left_stats, control, right_stats):
    ci = {}
    for label in ["overall", *left_stats["categories"]]:
        ci[label] = bridge.bootstrap(
            [
                (row["score"], control[ident]["score"])
                for ident, row in data.items()
                if row["score"] is not None
                and control[ident]["score"] is not None
                and (label == "overall" or row["category"] == label)
            ]
        )
    left, right = (r["effective_usage"]["answer"] for r in (left_stats, right_stats))
    return {
        "categories": ci,
        "reader_token_delta": (
            left["input_tokens"]
            + left["output_tokens"]
            - right["input_tokens"]
            - right["output_tokens"]
        ),
        "reader_provider_usd_delta": (left["usd_micros"] - right["usd_micros"]) / 1e6,
    }


def report(plan, jobs, traces, sdk, controls):
    graded = {r["request"]: r for r in rows(OUT / "answer-dispatch/grades.jsonl")}
    if graded.keys() != jobs.keys():
        raise ValueError("Joined write-card response roster is incomplete")
    paid = _meter_rows(campaign.DEFAULT_LEDGER, (RUN,)) if jobs else []
    fees = defaultdict(list)
    for r in paid:
        fees[r["candidate_hash"]].append(r)
    traces = traces | {k: (v, fees[compact.receipt_key(k)]) for k, v in graded.items()}
    result = {}
    for group in cards.GROUPS:
        grouped = defaultdict(list)
        for row in plan["entries"]:
            if row["group"] == group:
                grouped[row["arm"]].append(row)
        grouped["prior_sdk_4096"] = list(sdk[group].values())
        grouped["mem0"] = [r for r in controls[group] if r["arm"] == "mem0"]
        totals = {arm: metrics(recs, traces) for arm, recs in grouped.items()}
        result[group] = {
            "arms": {arm: totals[arm][1] for arm in totals},
            "paired": {arm: compare(*totals[CARD], *totals[arm]) for arm in totals if arm != CARD},
        }
    lock = read_json(OUT / "write-summary.json")
    economy = {}
    for group, outcome in result.items():
        uptime = lock["groups"][group]["write_wall_seconds"]
        watts, tariff = 225.0, 0.15
        incremental_kwh = watts / 1000 * uptime / 3600
        write_cost = incremental_kwh * tariff
        n = outcome["arms"][CARD]["questions"]
        economy[group] = {
            "write_wall_seconds_excluding_load_and_read_index": uptime,
            "write_provider_usd": 0,
            "assumed_power_watts": watts,
            "assumed_electricity_usd_per_kwh": tariff,
            "illustrative_write_energy_kwh": incremental_kwh,
            "illustrative_write_electricity_usd": write_cost,
            "comparison": {
                arm: {
                    "provider_per_read_savings_usd": -v["reader_provider_usd_delta"] / n,
                    "illustrative_break_even_reads": math.ceil(
                        write_cost / (-v["reader_provider_usd_delta"] / n)
                    )
                    if v["reader_provider_usd_delta"] < 0
                    else None,
                }
                for arm, v in outcome["paired"].items()
                if arm in {RAW, "prior_sdk_4096"}
            },
        }
    capture = bridge.RUN
    bridge.RUN = RUN
    try:
        audit = bridge.audit_reader_receipts(jobs) if jobs else None
    finally:
        bridge.RUN = capture
    response = {
        "answer_freeze_sha": sha(plan),
        "histories": result,
        "write_summary": lock,
        "new_requests": len(jobs),
        "new_usage": compact.usage(paid),
        "new_usd_micros": sum(x["actual"] or 0 for x in paid),
        "outstanding_microusd": sum(x["held"] for x in paid if x["actual"] is None),
        "exact_reader_envelopes": audit,
        "illustrative_amortization": economy,
    }
    campaign.write_json(OUT / "answer-result.json", response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "acquire", "report"))
    phase = parser.parse_args().action
    plan, jobs, traces, sdk, controls = freeze()
    if phase == "acquire" and jobs:
        native.OUT = OUT / "answer-dispatch"
        native.OUT.mkdir(exist_ok=True)
        native.RUN, native.CAP = RUN, CAP
        native.acquire(plan, jobs)
    elif phase == "report":
        report(plan, jobs, traces, sdk, controls)


if __name__ == "__main__":
    main()
