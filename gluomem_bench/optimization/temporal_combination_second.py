"""Prospectively replay already-frozen temporal policies on the second synthetic panel."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from gluomem.context import action_reader

from . import action_transfer as trial
from . import campaign, decision_reader, metering
from . import temporal_combination as temporal
from . import temporal_combination_cached as cached
from . import temporal_combination_joint as joint
from .action_transfer_resume import BoundedActionModel
from .chrono_reader import sha

OUT = temporal.OUT / "second"
FIXTURE = temporal.OUT.parent / "second-time"
RUN = "dec03-combine-temporal-second-v1"
CAP = 90_000
BASE_ARMS = ("active_control", "routed_lineage", "joint")
CACHED_ARMS = ("gated_selected", "gated_any")
ARMS = BASE_ARMS + CACHED_ARMS


def freeze():
    first = temporal.OUT / "blind"
    return {
        "role": "second prospective synthetic confirmation with frozen policies",
        "files": {
            str(file.relative_to(decision_reader.ROOT.parent)): decision_reader.digest_file(file)
            for file in (
                Path(__file__), Path(temporal.__file__), Path(joint.__file__),
                Path(cached.__file__), temporal.OUT / "freeze.json",
                first / "joint/freeze.json", temporal.OUT / "combined/freeze.json",
                temporal.OUT / "combined/any/freeze.json",
            )
        },
        "arms": list(ARMS),
        "gate_selected": "history mode plus a verified witness from the selected active handle",
        "gate_any": "history mode plus any verified witness in the mixed-time packet",
        "gates_else": "use the exact active control payload and cached reader response",
        "model": campaign.STUDENT,
        "ledger_run": RUN,
        "cap_microdollars": CAP,
        "total_temporal_cap_microdollars": temporal.CAP * 2 + joint.CAP + CAP,
    }


def load_or_replay(path, corpus, operation):
    if path.exists():
        return decision_reader.read(path)
    rows = temporal.replay(corpus, OUT, operation)
    campaign.write_json(path, rows)
    return rows


def route_jobs(initial):
    return {
        sha([ident, row["route"]]): (ident, row["route"])
        for ident, row in initial.items() if row["route"]
    }


def inputs_for(asks, initial, routed, mixed):
    base_jobs, base_keys = temporal.reader_jobs(asks, initial, routed)
    keys = {pair: key for pair, key in base_keys.items() if pair[0] != "prior_policy"}
    jobs = {key: base_jobs[key] for key in set(keys.values())}
    for ident, ask in asks.items():
        request = temporal.source(ask)
        if request["kind"] == "ordinary":
            payload = decision_reader.payload_for(ask, mixed[ident]["packet"], decision_reader.BASE)
        else:
            payload = action_reader.build_action_messages(
                request["query"], argument_names=request["fields"], evidence=mixed[ident]["packet"],
                compact=True, argument_enums=request["argument_enums"],
            )
        key = sha([ident, payload])
        jobs[key], keys["joint", ident] = (ident, payload), key
        gates = {
            "gated_selected": routed[ident]["witnesses"],
            "gated_any": mixed[ident]["witnesses"],
        }
        for arm, witnesses in gates.items():
            use_joint = routed[ident]["mode"] == "history" and bool(witnesses)
            policy = "joint" if use_joint else "active_control"
            keys[arm, ident] = keys[policy, ident]
    return jobs, keys


def withdrawal_sources(corpus):
    withdrawals = {}
    for parent in corpus["histories"]:
        withdrawn = set()
        for step in parent["steps"]:
            if step["op"] == "withdraw":
                withdrawn.add(step["source"])
            elif step["op"] == "ask":
                withdrawals[step["id"]] = set(withdrawn)
    return withdrawals


def historical_witnesses(packet):
    witnesses = set()
    for line in packet.splitlines():
        if line.startswith("Superseded historical evidence | Source "):
            pointer = json.loads(line.split("Source ", 1)[1].split(" | ", 1)[0])
            witnesses.add(tuple(pointer[:2]))
    return witnesses


def fee(fees, key):
    return fees[hashlib.sha256(key.encode()).hexdigest()]


def report(context, keys, answers, route):
    corpus, labels, initial, routed, mixed = context
    responses, reader_fees = answers
    routing_keys, route_fees = route
    withdrawals = withdrawal_sources(corpus)
    rows = []
    for (arm, ident), key in keys.items():
        item = labels[ident]
        use_router = arm == "routed_lineage" or arm in CACHED_ARMS
        if arm == "routed_lineage":
            packet = routed[ident]["packet"]
            local = initial[ident]["control_ms"] + routed[ident]["expand_ms"]
        elif arm == "joint" or arm in CACHED_ARMS and key == keys["joint", ident]:
            packet = mixed[ident]["packet"]
            local = initial[ident]["control_ms"] + mixed[ident]["lookup_ms"]
        else:
            packet = initial[ident]["control"]
            local = initial[ident]["control_ms"]
        history = historical_witnesses(packet)
        expected = set(item.get("witness_revisions", {}).items())
        withdrawn = {event for event, _ in history} & withdrawals[ident]
        response = responses[key]
        _, receipt, elapsed, prompt, completion, actual = fee(reader_fees, key)
        router_key = routing_keys.get(ident) if use_router else None
        if router_key:
            _, _, route_ms, route_prompt, route_completion, route_cost = fee(route_fees, router_key)
            local += initial[ident]["offer_ms"]
        else:
            route_ms = route_prompt = route_completion = route_cost = 0
        rows.append({
            "arm": arm, "id": ident, "intent": item["temporal_intent"],
            "mode": routed[ident]["mode"] if use_router else None,
            "answer": response["answer"], "answer_key": key,
            "receipt": receipt, "answer_status": response["status"],
            "history_exposed": bool(history), "matching_witnesses": len(history & expected),
            "off_target_witnesses": len(history - expected),
            "withdrawn_target_exposures": len(withdrawn),
            "reader_ms": elapsed, "router_ms": route_ms, "local_ms": local,
            "pipeline_ms": local + elapsed + route_ms,
            "reader_tokens": prompt + completion, "router_tokens": route_prompt + route_completion,
            "reader_microdollars": actual, "router_microdollars": route_cost,
            **decision_reader.grade_answer(response["answer"], item),
        })
    campaign.write_json(OUT / "scores.json", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    by = {(row["arm"], row["id"]): row for row in rows}
    summaries = {}
    for arm, group in groups.items():
        intents = defaultdict(list)
        for row in group:
            intents[row["intent"]].append(row)
        latencies = sorted(row["pipeline_ms"] for row in group)
        total = decision_reader.summary(group)
        summaries[arm] = total | {
            "by_intent": {
                intent: decision_reader.summary(subset) | {
                    metric: sum(row[metric] for row in subset)
                    for metric in ("history_exposed", "matching_witnesses", "off_target_witnesses",
                                   "withdrawn_target_exposures")
                } for intent, subset in intents.items()
            },
            "nonhistorical_exposures": sum(
                row["history_exposed"] for row in group if row["intent"] != "superseded_record"
            ),
            "attributed_tokens": sum(row["reader_tokens"] + row["router_tokens"] for row in group),
            "attributed_microdollars": sum(
                row["reader_microdollars"] + row["router_microdollars"] for row in group
            ),
            "attributed_pipeline_p50_ms": latencies[math.ceil(len(group) * 0.5) - 1],
            "attributed_pipeline_p95_ms": latencies[math.ceil(len(group) * 0.95) - 1],
            "paired_relative_to": {
                other: {
                    "wins": counter[False, True],
                    "losses": counter[True, False],
                }
                for other in ARMS if other != arm
                for counter in (Counter(
                    (by[other, row["id"]]["success"], row["success"]) for row in group
                ),)
            },
        }
    campaign.write_json(OUT / "summary.json", summaries)


def run(manifest, offline):
    fixture_manifest = decision_reader.read(FIXTURE / "manifest.json")
    hashes = fixture_manifest["sha256"]
    for file in ("holdout.json", "holdout-gold.json"):
        if decision_reader.digest_file(FIXTURE / file) != hashes[file]:
            raise ValueError(f"Frozen confirmation file changed: {file}")
    corpus = decision_reader.read(FIXTURE / "holdout.json")
    asks = decision_reader.question_index(corpus)
    initial_path = OUT / "initial.json"
    initial = load_or_replay(initial_path, corpus, temporal.initial)
    joint_path = OUT / "joint.json"
    mixed = load_or_replay(
        joint_path, corpus, lambda memory, ident, request: joint.build(
            memory, ident, request, initial,
        ) if request["kind"] != "ordinary" else {
            "packet": initial[ident]["control"], "witnesses": [], "lookup_ms": 0,
        },
    )
    jobs = route_jobs(initial)
    dispatch = manifest | {
        "fixture_sha256": hashes,
        "fixture_manifest_sha256": decision_reader.digest_file(FIXTURE / "manifest.json"),
        "initial_sha256": decision_reader.digest_file(initial_path),
        "joint_sha256": decision_reader.digest_file(joint_path),
        "routing_jobs_sha256": sha(jobs),
    }
    trial.frozen(OUT / "dispatch.json", dispatch)
    if offline:
        return
    for directory in ("route", "answer"):
        (OUT / directory).mkdir(exist_ok=True)
    trial.RUN, trial.CAP = RUN, CAP
    original_model = metering.MeteredModel
    metering.MeteredModel = BoundedActionModel
    try:
        raw_routes, route_fees = trial.live_read(OUT / "route", "fresh", jobs, dispatch)
        routing_keys = {ident: key for key, (ident, _) in jobs.items()}
        answers = {row["id"]: row["answer"] for row in raw_routes.values()}

        def finish(memory, ident, _):
            base = initial[ident]
            start = perf_counter()
            mode, handle = temporal.validated_route(answers.get(ident, ""), base["offers"])
            witnesses = []
            if mode == "history":
                packet, witnesses = temporal.history_packet(memory.client, handle)
            else:
                packet = base["current"]
            return {"mode": mode, "packet": packet, "witnesses": witnesses,
                    "expand_ms": (perf_counter() - start) * 1000}

        routed_path = OUT / "candidate.json"
        routed = load_or_replay(routed_path, corpus, finish)
        reader_jobs, keys = inputs_for(asks, initial, routed, mixed)
        trial.frozen(OUT / "answer/manifest.json", {
            "candidate_sha256": decision_reader.digest_file(routed_path),
            "jobs_sha256": sha(reader_jobs),
        })
        responses = trial.live_read(OUT / "answer", "old", reader_jobs, dispatch)
        labels = decision_reader.read(FIXTURE / "holdout-gold.json")
        if labels.keys() != asks.keys():
            raise ValueError("Evaluator labels have a different case roster")
        report(
            (corpus, labels, initial, routed, mixed), keys, responses, (routing_keys, route_fees),
        )
    finally:
        metering.MeteredModel = original_model
        usage = campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        campaign.write_json(OUT / "usage.json", usage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "offline", "live"))
    phase = parser.parse_args().phase
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = freeze()
    path = OUT / "freeze.json"
    if phase == "freeze":
        trial.frozen(path, manifest)
        return
    if decision_reader.read(path) != manifest:
        raise ValueError("The frozen confirmation policy changed")
    run(manifest, phase == "offline")


if __name__ == "__main__":
    main()
