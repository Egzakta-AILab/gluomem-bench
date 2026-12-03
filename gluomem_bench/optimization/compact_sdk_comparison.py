"""Common-reader comparison of compact SDK packets on the approved LoCoMo panels."""

import argparse
import hashlib
from collections import Counter, defaultdict

from gluomem_bench.bench.suite_campaign import reader_messages

from . import campaign
from . import scale_native_bridge as bridge
from . import scale_native_replay as native
from . import scale_product_bridge_answers as product
from .chrono_reader import read_json, rows, sha
from .scaled_campaign_report import _meter_rows

OUT = bridge.OUT.parent.parent / "compact-261203/comparison"
SOURCE = OUT.parent / "product"
BUDGETS = {
    "native_character": 4096,
    "compact_character": 4096,
    "compact_native": 4096,
    "native_character_2048": 2048,
    "compact_native_2048": 2048,
}
CANDIDATES = ("compact_character", "compact_native", "compact_native_2048")
PHASES = {
    "selection": ("conv-44", 48, 500_000),
    "replication": ("conv-47", 150, 1_000_000),
}


def frozen(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Frozen compact comparison changed at {path.name}")
    else:
        campaign.write_json(path, data)


def receipt_key(request):
    return hashlib.sha256(request.encode()).hexdigest()


def run_name(phase):
    return f"dec03-compact-{phase}-locomo-v1"


def history_data():
    bridge_plan, bridge_jobs = bridge.freeze()
    realized = read_json(bridge.OUT / "result.json")
    if realized["plan_sha256"] != sha(bridge_plan):
        raise ValueError("Common rubric bridge freeze differs from its verified results")
    original, native_jobs = native.freeze()
    original_run = bridge.RUN
    bridge.RUN = native.RUN
    try:
        bridge.audit_reader_receipts(native_jobs)
    finally:
        bridge.RUN = original_run
    sdk_plan, _, _, _ = product.freeze()
    sdk_realized = read_json(product.OUT / "answer-result.json")
    if sdk_realized["answer_plan_sha"] != sha(sdk_plan):
        raise ValueError("Prior product answers do not match their frozen manifest")

    archive, traces, roster, controls = {}, {}, {}, defaultdict(list)

    def admit(run, entries, jobs, path):
        grades = {r["request"]: r for r in rows(path)}
        if set(grades) != jobs.keys():
            raise ValueError("A prior reader roster has missing or foreign grades")
        fee = defaultdict(list)
        for item in _meter_rows(campaign.DEFAULT_LEDGER, (run,)):
            if item["actual"] is not None:
                fee[item["candidate_hash"]].append(item)
        for entry in entries:
            request, ident = entry["request"], entry["id"]
            sample, messages = jobs[request]
            receipts, grade = fee[receipt_key(request)], grades[request]
            if grade["score"] is not None and sorted(x["stage"] for x in receipts) != [
                "scale-native.answer",
                "scale-native.grade",
            ]:
                raise ValueError("An original grade lacks the exact settled reader and judge pair")
            if grade["score"] is not None:
                archive.setdefault((ident, sha(messages)), request)
            traces[request] = (grade, receipts)
            roster[ident] = sample
            controls[entry["group"]].append(entry | {"resolved_request": request})

    admit(bridge.RUN, bridge_plan["entries"], bridge_jobs, bridge.OUT / "grades.jsonl")
    admit(
        native.RUN,
        [r | {"group": "conv-47"} for r in original["entries"]],
        native_jobs,
        native.OUT / "grades.jsonl",
    )
    raw_sdk = {r["id"]: r["text"] for r in rows(product.PACKETS) if r["arm"] == product.PRODUCT_ARM}
    paid_sdk = {r["request"]: r for r in rows(product.OUT / "answer-dispatch/grades.jsonl")}
    sdk_fee = defaultdict(list)
    for receipt in _meter_rows(campaign.DEFAULT_LEDGER, (product.RUN,)):
        if receipt["actual"] is not None:
            sdk_fee[receipt["candidate_hash"]].append(receipt)
    for entry in sdk_plan["reader_entries"]:
        ident = entry["id"]
        messages = reader_messages(roster[ident].reader_question, raw_sdk[ident])
        if sha(messages) != entry["reader_messages_sha"]:
            raise ValueError("Archived SDK packet differs from its paid reader request")
        request = entry["reuse"] or entry["request"]
        if not entry["reuse"]:
            accounted = sdk_fee[receipt_key(request)]
            grade = paid_sdk[request]
            if grade["score"] is not None and len(accounted) != 2:
                raise ValueError("Prior SDK grade lacks a settled receipt pair")
            traces[request] = (grade, accounted)
        if traces[request][0]["score"] is not None:
            archive.setdefault((ident, sha(messages)), request)
        controls["conv-44"].append(
            entry
            | {
                "arm": "prior_sdk_4096",
                "group": "conv-44",
                "resolved_request": request,
                "bytes": len(raw_sdk[ident].encode()),
            }
        )
    return roster, controls, archive, traces


def stages(phase):
    group, _, _ = PHASES[phase]
    if phase == "selection":
        return list(BUDGETS)
    choice = read_json(OUT / "selection-decision.json")
    selection_report = read_json(OUT / "selection-result.json")
    if choice["selection_report_sha"] != sha(selection_report):
        raise ValueError("Selection evidence changed")
    if group != "conv-47":
        raise ValueError("Replication requires the second fixed history")
    winner = choice["nominee"]
    equal = "native_character_2048" if BUDGETS[winner] == 2048 else "native_character"
    return sorted({winner, equal, "native_character"})


def phase_plan(phase):
    group, count, cap = PHASES[phase]
    roster, controls, reuse, traces = history_data()
    roster = {i: s for i, s in roster.items() if s.conv_id == group}
    if len(roster) != count:
        raise ValueError("Archived matched roster differs from approved fixed history")
    source = SOURCE / "packets.local.jsonl"
    integrity_path = SOURCE / "packet-freeze.json"
    integrity = read_json(integrity_path)
    proof = integrity["groups"][group]
    native_input = read_json(bridge.unified_public.OUT / "freeze.json")
    if (
        not integrity["no_hosted_calls"]
        or not integrity["all_packets_match_admitted_source_text"]
        or not integrity["all_packets_within_cap"]
        or integrity["conv44_original_corpus_sha"] != native_input["corpus_hash"]
        or not proof["exact_persisted_store"]
        or not proof["explicit_admission_only"]
        or proof["questions"] != count
        or len(proof["source_receipts"]) != proof["page_count"]
        or group == "conv-44"
        and proof["prior_sdk_exact"] != count
    ):
        raise ValueError("Compact SDK source-preserving replay failed integrity")
    reference_packets = {
        (r["id"], r["arm"]): r for r in integrity["packet_receipts"] if r["group"] == group
    }
    if phase == "replication":
        prior_freeze = read_json(OUT / "selection-freeze.json")
        if prior_freeze["packet_archive_sha"] != bridge.file_sha(source) or prior_freeze[
            "packet_integrity_sha"
        ] != bridge.file_sha(integrity_path):
            raise ValueError("Replication SDK packet archive changed after selection freeze")
    arms = stages(phase)
    items = [r for r in rows(source) if r["group"] == group and r["arm"] in arms]
    expected = {(ident, arm) for ident in roster for arm in arms}
    if len(items) != len(expected) or {(r["id"], r["arm"]) for r in items} != expected:
        raise ValueError("Compact SDK packets differ from the frozen approved roster")
    entries, jobs, dedupe = [], {}, {}
    for row in sorted(items, key=lambda r: (r["id"], r["arm"])):
        ident, arm, text = row["id"], row["arm"], row["text"]
        sample = roster[ident]
        packet_bytes = len(text.encode())
        if (
            sha(text) != row["packet_sha"]
            or packet_bytes != row["bytes"]
            or packet_bytes > BUDGETS[arm]
            or row["budget"] != BUDGETS[arm]
            or reference_packets.get((ident, arm)) != {k: v for k, v in row.items() if k != "text"}
        ):
            raise ValueError("Compact SDK packet failed its predeclared hash or byte envelope")
        messages = reader_messages(sample.reader_question, text)
        key = ident, sha(messages)
        if key in reuse:
            request = reuse[key]
            origin = "settled_exact"
        elif key in dedupe:
            request = dedupe[key]
            origin = "same_phase_exact"
        else:
            request = sha([phase, ident, messages])
            dedupe[key], jobs[request] = request, (sample, messages)
            origin = "new"
        entries.append(
            {
                "id": ident,
                "arm": arm,
                "category": sample.category_name,
                "request": request,
                "reader_messages_sha": key[1],
                "packet_sha": row["packet_sha"],
                "bytes": packet_bytes,
                "lookup_latency_ms": row.get("latency_ms"),
                "origin": origin,
            }
        )
    plan = {
        "phase": phase,
        "fixed_history": group,
        "questions": count,
        "candidate_arms": arms,
        "controls": controls[group],
        "entries": entries,
        "new_requests": len(jobs),
        "packet_archive_sha": bridge.file_sha(source),
        "packet_integrity_sha": bridge.file_sha(integrity_path),
        "verified_source": proof,
        "source_lifecycle": "Alternative source-preserving local store"
        if phase == "replication"
        else "Original source-first inputs replayed into a local store",
        "judge_sha": sha(native.JUDGE),
        "reader_token_cap": 512,
        "judge_token_cap": 256,
        "collection": "deny",
        "model": campaign.STUDENT,
        "cap_microusd": cap,
        "rubric": "Highest conv-44 accuracy, then fewest reader tokens, then arm name.",
        "gates": "Improved score with no more tokens, or >=20% fewer tokens within 2 pp.",
        "bootstrap": "Paired question-level, conditional on one previously evaluated history.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    frozen(OUT / f"{phase}-freeze.json", plan)
    return plan, jobs, traces


def usage(receipts):
    return {
        stage: {
            "calls": len(items),
            "input_tokens": sum(x["prompt"] or 0 for x in items),
            "output_tokens": sum(x["completion"] or 0 for x in items),
            "usd_micros": sum(x["actual"] or 0 for x in items),
            "p95_ms": native.p95([x["elapsed_ms"] for x in items if x["elapsed_ms"] is not None]),
        }
        for stage in ("answer", "grade")
        if (items := [x for x in receipts if x["stage"] == f"scale-native.{stage}"])
    }


def meter_audit(phase, jobs):
    old = bridge.RUN
    bridge.RUN = run_name(phase)
    try:
        return bridge.audit_reader_receipts(jobs)
    finally:
        bridge.RUN = old


def summarize(phase, plan, jobs, traces):
    path = OUT / phase / "grades.jsonl"
    graded = {r["request"]: r for r in rows(path)}
    if graded.keys() != jobs.keys():
        raise ValueError("Unfinished live compact phase")
    paid = _meter_rows(campaign.DEFAULT_LEDGER, (run_name(phase),)) if jobs else []
    by_request = defaultdict(list)
    for row in paid:
        by_request[row["candidate_hash"]].append(row)
    traces = traces | {
        request: (grade, by_request[receipt_key(request)]) for request, grade in graded.items()
    }
    entries = defaultdict(dict)
    stats = {}
    all_entries = plan["controls"] + plan["entries"]
    for entry in all_entries:
        arm, ident = entry["arm"], entry["id"]
        request = entry.get("resolved_request", entry["request"])
        grade, receipt = traces[request]
        entries[arm][ident] = entry | {
            "score": grade["score"],
            "receipt": receipt,
            "outcome_status": grade["status"],
        }
    for arm, entries_by_id in entries.items():
        data = list(entries_by_id.values())
        categories = sorted({r["category"] for r in data})
        stats[arm] = {
            "questions": len(data),
            "correct": sum(x["score"] == 1 for x in data),
            "ungraded": sum(x["score"] is None for x in data),
            "statuses": Counter(x["outcome_status"] for x in data),
            "bytes": sum(x["bytes"] for x in data),
            "lookup_p95_ms": native.p95(
                [x["lookup_latency_ms"] for x in data if x.get("lookup_latency_ms") is not None]
            ),
            "effective_usage": usage([r for x in data for r in x["receipt"]]),
            "reused_exact": sum(x.get("origin") == "settled_exact" for x in data),
            "same_phase_duplicates": sum(x.get("origin") == "same_phase_exact" for x in data),
            "categories": {
                cat: {
                    "n": len(subset),
                    "correct": sum(x["score"] == 1 for x in subset),
                    "ungraded": sum(x["score"] is None for x in subset),
                }
                for cat in categories
                if (subset := [x for x in data if x["category"] == cat])
            },
        }

    def tokens(arm):
        answer = stats[arm]["effective_usage"].get("answer", {})
        return answer.get("input_tokens", 0) + answer.get("output_tokens", 0)

    comparisons = defaultdict(dict)
    for arm in plan["candidate_arms"]:
        if arm not in CANDIDATES:
            continue
        for baseline, other in entries.items():
            if baseline == arm:
                continue
            subset = entries[arm]
            category = sorted(stats[arm]["categories"])
            bootstrap = {
                label: bridge.bootstrap(
                    [
                        (entry["score"], other[ident]["score"])
                        for ident, entry in subset.items()
                        if entry["score"] is not None
                        and other[ident]["score"] is not None
                        and (label == "overall" or entry["category"] == label)
                    ]
                )
                for label in ["overall", *category]
            }
            delta = (stats[arm]["correct"] - stats[baseline]["correct"]) / plan["questions"]
            saved = 1 - tokens(arm) / tokens(baseline) if tokens(baseline) else None
            clean = stats[arm]["ungraded"] <= stats[baseline]["ungraded"]
            passes = (
                saved is not None
                and clean
                and (
                    delta > 0
                    and tokens(arm) <= tokens(baseline)
                    or delta >= -0.02
                    and saved >= 0.20
                )
            )
            comparisons[arm][baseline] = {
                "delta_missing_zero": delta,
                "reader_token_fraction_saved": saved,
                "passes_point_gate": passes,
                "no_added_ungraded": clean,
                "conditional_pair_bootstrap": bootstrap,
            }
    report = {
        "phase": phase,
        "freeze_sha": sha(plan),
        "arms": stats,
        "comparisons": comparisons,
        "usage_new": usage(paid),
        "new_requests": len(jobs),
        "new_settled_usd_micros": sum(r["actual"] or 0 for r in paid),
        "new_outstanding_microusd": sum(r["held"] for r in paid if r["actual"] is None),
        "live_reader_receipt_audit": meter_audit(phase, jobs) if jobs else None,
    }
    campaign.write_json(OUT / f"{phase}-result.json", report)
    if phase == "selection":
        nominee = min(CANDIDATES, key=lambda arm: (-stats[arm]["correct"], tokens(arm), arm))
        frozen(
            OUT / "selection-decision.json",
            {
                "nominee": nominee,
                "criterion": plan["rubric"],
                "selection_report_sha": sha(report),
                "same_byte_control": "native_character_2048"
                if BUDGETS[nominee] == 2048
                else "native_character",
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("action", choices=("freeze", "acquire", "report"))
    args = parser.parse_args()
    plan, jobs, traces = phase_plan(args.phase)
    if args.action == "acquire" and jobs:
        native.OUT = OUT / args.phase
        native.OUT.mkdir(exist_ok=True)
        native.RUN, native.CAP = run_name(args.phase), plan["cap_microusd"]
        native.acquire(plan, jobs)
    elif args.action == "report":
        summarize(args.phase, plan, jobs, traces)


if __name__ == "__main__":
    main()
