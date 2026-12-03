"""Replay one frozen retrieval router on a new synthetic chronology."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from statistics import fmean

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2]))

from dotenv import dotenv_values
from gluomem_bench.optimization import campaign, metering, unified_search
from gluomem_bench.optimization.chrono_actions import messages
from gluomem_bench.optimization.chrono_reader import open_ledger
from gluomem_bench.optimization.decision_reader import grade_answer
from gluomem_bench.optimization.multitask_live import digest, key
from gluomem_bench.optimization.scaled_rank import BYTE_BUDGET, _dated, _History, _pack, _rank_group
from gluomem_bench.optimization.unified_search_actions import (
    ARCHIVE, BASE, BoundedStudentLedger, chronology, read, rows, sha,
)
from gluomem_bench.optimization.unified_search_adaptive import ALT, OUT as ADAPTIVE, route
from gluomem_bench.optimization.unified_search_adaptive_features import features, index_features

FRESH = OUT.parent / "fresh"
POLICY_ID = "random_10943"
CAP = 590_000
MAX_OUTPUT = 768
WORKERS = 8
PROTOCOL = "action-exact-json-v2"


def build_plan():
    freeze = read(ADAPTIVE / "freeze.json")
    policy = freeze["nominees"][POLICY_ID]
    manifest = unified_search.public_manifest()
    assert manifest["model"] == campaign.STUDENT and manifest["packet_bytes"] == BYTE_BUDGET
    rank_policies = manifest["rank_policies"]
    groups = defaultdict(list)
    for case in chronology(FRESH / "holdout.json"):
        groups[id(case.units)].append(case)
    plan = {}
    requests = {}
    for cases in groups.values():
        start = time.perf_counter_ns()
        history = _History.build(_dated(cases[0].units))
        ranks = _rank_group(history, tuple(dict.fromkeys(c.query for c in cases)), ("word", "char"))
        rank_ns = (time.perf_counter_ns() - start) // len(cases)
        for case in cases:
            start = time.perf_counter_ns()
            channels = ranks[case.query]
            word = _pack(history, (channels["word"],), rank_policies["base"])
            char = _pack(history, (channels["char"],), rank_policies["gepa"])
            signals = features(case.query, word, char, channels["word"], channels["char"])
            selected = route(policy, signals)
            plan[case.id] = {
                "dataset": case.dataset, "task": case.task, "group": case.group,
                "example": case.id, "signals": signals, "selected": selected,
                "rank_ns": rank_ns, "packet_features_ns": time.perf_counter_ns() - start,
            }
            for arm, packet in ((BASE, word), (ALT, char)):
                assert len(packet.text.encode("utf-8")) == packet.bytes_used <= BYTE_BUDGET
                payload = messages(case.query, packet.text, manifest["reader_instructions"]["seed"])
                assert len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) <= 8192
                requests[case.id, arm] = (payload, packet.bytes_used, digest(packet.text))
    assert len(plan) == 84 and len(requests) == 168
    reg = {
        "protocol": PROTOCOL, "policy": policy, "policy_id": POLICY_ID,
        "implementation_sha256": sha(Path(__file__)),
        "source_sha256": sha(FRESH / "holdout.json"),
        "gold_sha256": sha(FRESH / "holdout-gold.json"),
        "fresh_manifest_sha256": sha(FRESH / "manifest.json"),
        "policy_freeze_sha256": sha(ADAPTIVE / "freeze.json"),
        "reader_manifest_sha256": sha(ARCHIVE / "outcomes-manifest.json"),
        "model": manifest["model"], "cap_microusd": CAP, "workers": WORKERS,
        "max_output_tokens": MAX_OUTPUT, "reservation_prompt_token_ceiling": 16384,
        "requests": {
            f"{ident}/{arm}": {"packet_sha256": packet_sha, "bytes": size, "payload_sha256": digest(json.dumps(payload,ensure_ascii=False))}
            for (ident, arm), (payload, size, packet_sha) in requests.items()
        },
        "routes": {ident: row["selected"] for ident, row in plan.items()},
    }
    signature = hashlib.sha256(json.dumps(reg, sort_keys=True).encode()).hexdigest()
    reg |= {"ledger_run": f"dec03-transfer-carry-{signature[:12]}", "fingerprint": signature}
    registered = OUT / "plan.json"
    if registered.exists():
        assert read(registered) == reg, "Frozen acquisition plan changed"
    else:
        campaign.write_json(registered, reg)
    return reg, plan, requests


def collect(reg, plan, requests):
    labels = read(FRESH / "holdout-gold.json")  # used only after model responses
    assert labels.keys() == plan.keys()
    credential = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(
        OUT.parents[4] / ".env.local", interpolate=False
    ).get("OPENROUTER_API_KEY")
    assert credential, "OpenRouter credential unavailable"
    ledger = open_ledger(reg["fingerprint"], run=reg["ledger_run"], cap=CAP)
    model = metering.MeteredModel(
        role="student", key=credential, model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES, ledger=BoundedStudentLedger(ledger), client=metering.post_json,
    )
    destination = OUT / "fresh-receipts.jsonl"
    existing = {(row["example"], row["arm"]) for row in rows(destination)} if destination.exists() else set()
    settled_or_reserved = meter_rows(reg["ledger_run"])
    if settled_or_reserved.keys() - existing:
        raise RuntimeError("Ledger has dispatch without a local receipt. Inspect before proceeding.")
    assert len(existing) <= len(requests) and existing <= requests.keys()
    pending = sorted(requests.keys() - existing)
    random.Random(10943).shuffle(pending)

    def work(job):
        ident, arm = job
        payload, size, packet_sha = requests[job]
        start = time.perf_counter()
        status = "scored"
        with metering.trace_scope(f"unified.answer.{arm}", case_id=f"confirmation/everyday/{ident}", candidate=arm):
            try:
                answer = model(payload, max_output_tokens=MAX_OUTPUT)
            except (OSError, RuntimeError, ValueError, KeyError) as err:
                status = type(err).__name__
                answer = ""
        grade = grade_answer(answer, labels[ident])
        return {
            **{k: plan[ident][k] for k in ("dataset", "task", "group", "example")},
            **grade,
            "arm": arm, "status": status, "protocol": PROTOCOL,
            "value": float(grade["success"]) if status == "scored" else None,
            "ask_ms": round((time.perf_counter() - start) * 1000),
            "bytes": size, "packet_sha256": packet_sha,
            "baseline_bytes": plan[ident]["signals"]["word_bytes"],
        }

    with destination.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for count, row in enumerate(pool.map(work, pending), 1):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if count % 24 == 0 or count == len(pending):
                print(f"Recorded {len(existing) + count}/{len(requests)} responses", flush=True)


def meter_rows(run):
    from gluomem_bench.optimization.scaled_campaign_report import _meter_rows

    by_request = defaultdict(list)
    for row in _meter_rows(campaign.DEFAULT_LEDGER, (run,)):
        ident = row["case_id"].rsplit("/", 1)[-1]
        arm = row["candidate_hash"]
        by_request[ident, arm].append(row)
    return by_request


def evaluate(table, dispatch):
    baseline = unified_search._details(table, None)
    outcomes = {}
    for name, select in (
        (BASE, lambda k, _: BASE),
        (ALT, lambda k, _: ALT),
        (POLICY_ID, lambda k, _: dispatch[k]),
    ):
        detail = unified_search._comparison(table, None, baseline, selector=select)
        detail["switch_rate"] = detail["switched"] / len(table)
        detail["gates"]["switch_ceiling"] = detail["switch_rate"] <= 0.60
        detail["fitness"] = detail["robust"] if all(detail["gates"].values()) else 0.0
        detail["exact_success_count"] = sum(table[k][select(k, None)]["value"] == 1 for k in table)
        if name != BASE:
            detail["paired"] = dict(Counter(
                ("gain" if new > old else "loss" if new < old else "tie")
                if new is not None and old is not None else "ungraded"
                for k in table
                for new, old in [(table[k][select(k, None)]["value"], table[k][BASE]["value"])]
            ))
        outcomes[name] = detail
    return outcomes


def report(reg, plan):
    local_rows = rows(OUT / "fresh-receipts.jsonl")
    usage = meter_rows(reg["ledger_run"])
    local = defaultdict(dict)
    local_dispatch = {}
    for row in local_rows:
        task_key = unified_search._key(row)
        arm = row["arm"]
        assert arm not in local[task_key]
        receipt = usage[task_key.example, arm]
        if row["status"] == "scored":
            assert len(receipt) == 1 and receipt[0]["actual"] is not None and receipt[0]["served_model"] == campaign.STUDENT
        local[task_key][arm] = row | unified_search._receipt_totals(receipt)
        local_dispatch[task_key] = plan[task_key.example]["selected"]
    assert len(local) == 84 and len(local_rows) == 168 and all(set(arms) == {BASE, ALT} for arms in local.values())
    public_table = unified_search._public("confirmation")
    public = {k: {a: arms[a] for a in (BASE, ALT)} for k, arms in public_table.items()}
    assert len(public) == 448 and not (public.keys() & local.keys())
    public_features = index_features(ADAPTIVE, "confirmation")
    assert all(
        public[k][arm]["packet_sha256"] == public_features[k][f"{lane}_sha256"]
        for k in public for arm, lane in ((BASE, "word"), (ALT, "char"))
    )
    public_dispatch = {k: route(reg["policy"], public_features[k]["signals"]) for k in public}
    forward = evaluate(public | local, public_dispatch | local_dispatch)
    fresh = evaluate(local, local_dispatch)
    billed = unified_search._receipt_totals([r for rs in usage.values() for r in rs])
    from math import ceil
    costs = sorted((r["rank_ns"] + r["packet_features_ns"]) / 1e6 for r in plan.values())
    result = {
        "fresh_cases": len(local), "archived_public_cases": len(public),
        "fresh_metered_experiment": billed,
        "fresh_status": dict(Counter(r["status"] for r in local_rows)),
        "fresh_local_dual_rank_and_packet_ms": {"p50": costs[ceil(len(costs)*0.50)-1], "p95": costs[ceil(len(costs)*0.95)-1]},
        "fresh": fresh, "forward_five_families": forward,
    }
    campaign.write_json(OUT / "results.json", result)
    campaign.write_json(OUT / "fresh-routing.json", list(plan.values()))
    print(json.dumps({
        "billing": billed, "statuses": result["fresh_status"],
        "fresh": {name: [row["robust"], row["switched"], row["exact_success_count"], row["gates"]] for name, row in fresh.items()},
        "forward": {name: [row["robust"], row["switched"], row["gates"]] for name, row in forward.items()},
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "collect", "report"))
    options = parser.parse_args()
    reg, plan, requests = build_plan()
    if options.phase == "collect":
        collect(reg, plan, requests)
    elif options.phase == "report":
        report(reg, plan)
    else:
        print(json.dumps({"run": reg["ledger_run"], "cases": len(plan), "routes": dict(Counter(reg["routes"].values()))}))


if __name__ == "__main__":
    main()
