"""Post-hoc blind-panel diagnostic with one reader and a mixed-time evidence packet."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from gluomem.context import action_reader

from . import action_transfer as trial
from . import campaign, decision_reader, metering
from . import temporal_combination as temporal
from .action_transfer_resume import BoundedActionModel
from .chrono_reader import sha

OUT = temporal.OUT / "blind" / "joint"
RUN = "dec03-combine-temporal-blind-joint-v1"
CAP = 220_000
CHAIN_LIMIT = 3
HISTORY_BYTES = 2048


def freeze():
    blind = temporal.OUT / "blind"
    return {
        "role": "post-hoc diagnostic after observing first-stage blind routing counts",
        "code_sha256": decision_reader.digest_file(Path(__file__)),
        "parent_freeze_sha256": decision_reader.digest_file(temporal.OUT / "freeze.json"),
        "panel_manifest_sha256": decision_reader.digest_file(blind / "manifest.json"),
        "initial_control_sha256": decision_reader.digest_file(blind / "initial.json"),
        "model": campaign.STUDENT,
        "caps": {"chains": CHAIN_LIMIT, "historical_bytes": HISTORY_BYTES,
                 "packet_bytes": temporal.PACKET_BYTES, "microdollars": CAP},
        "policy": (
            "Check the top active records offered by native scoped then broadened verified search. "
            "For the first three handles, expand native retained verified lineage regardless "
            "of apparent temporal intent. Add whole unique historical lines under the history cap; "
            "reserve remaining capacity for active evidence. Keep the matched compact reader."
        ),
    }


def build(memory, ident, request, initial):
    start = perf_counter()
    base = initial[ident]["current"]
    rows, sources, seen = [], [], set()
    remaining = HISTORY_BYTES
    for handle in list(temporal.offers(memory.client, request))[:CHAIN_LIMIT]:
        old, witnesses = temporal.history_packet(memory.client, handle)
        for line, witness in zip(old.splitlines(keepends=True), witnesses, strict=True):
            size = len(line.encode("utf-8"))
            if line not in seen and size <= remaining:
                rows.append(line)
                sources.append(witness)
                remaining -= size
                seen.add(line)
    history = "".join(rows)
    items = [{"text": line} for line in base.splitlines()]
    active = temporal.chrono_gluo.pack_evidence(
        items, temporal.PACKET_BYTES - len(history.encode("utf-8")),
    )
    return {
        "packet": active + history, "witnesses": sources,
        "lookup_ms": (perf_counter() - start) * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "offline", "live"))
    phase = parser.parse_args().phase
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = freeze()
    manifest_path = OUT / "freeze.json"
    if phase == "freeze":
        trial.frozen(manifest_path, frozen)
        return
    if decision_reader.read(manifest_path) != frozen:
        raise ValueError("The diagnostic configuration has changed")
    fixture = temporal.PANELS["blind"]
    place = OUT.parent
    files = decision_reader.read(place / "manifest.json")["fixture"]
    for file, expected in files.items():
        if decision_reader.digest_file(fixture / file) != expected:
            raise ValueError("The frozen fixture has changed")
    corpus = decision_reader.read(fixture / "holdout.json")
    asks = decision_reader.question_index(corpus)
    initial = decision_reader.read(place / "initial.json")
    packet_path = OUT / "packets.json"
    if packet_path.exists():
        packets = decision_reader.read(packet_path)
    else:
        packets = temporal.replay(
            corpus, OUT, lambda memory, ident, request: build(memory, ident, request, initial)
        )
        campaign.write_json(packet_path, packets)
    jobs = {}
    for ident, ask in asks.items():
        request = temporal.source(ask)
        payload = action_reader.build_action_messages(
            request["query"], argument_names=request["fields"], evidence=packets[ident]["packet"],
            compact=True, argument_enums=request["argument_enums"],
        )
        jobs[sha([ident, payload])] = ident, payload
    dispatch = {
        "freeze": frozen, "packets_sha256": decision_reader.digest_file(packet_path),
        "jobs_sha256": sha(jobs),
    }
    trial.frozen(OUT / "dispatch.json", dispatch)
    if phase == "offline":
        return
    original_model = metering.MeteredModel
    trial.RUN, trial.CAP = RUN, CAP
    metering.MeteredModel = BoundedActionModel
    try:
        responses, fees = trial.live_read(OUT, "fresh", jobs, dispatch)
        report(fixture, jobs, responses, fees, packets)
    finally:
        metering.MeteredModel = original_model
        usage = campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        campaign.write_json(OUT / "usage.json", usage)


def report(fixture, jobs, responses, fees, packets):
    labels = decision_reader.read(fixture / "holdout-gold.json")
    rows = []
    for key, (ident, _) in jobs.items():
        answer = responses[key]["answer"]
        label = labels[ident]
        packet = packets[ident]
        _, receipt, elapsed, prompt, completion, cost = fees[
            hashlib.sha256(key.encode()).hexdigest()
        ]
        expected = set(label.get("witness_revisions", {}).items())
        found = {tuple(pair) for pair in packet["witnesses"]}
        rows.append({
            "id": ident, "intent": label["temporal_intent"], "answer": answer,
            "receipt": receipt, "elapsed_ms": elapsed, "lookup_ms": packet["lookup_ms"],
            "history_exposed": bool(found), "matching_history_witnesses": len(expected & found),
            "off_target_history_witnesses": len(found - expected),
            "prompt_tokens": prompt, "completion_tokens": completion, "microdollars": cost,
            **decision_reader.grade_answer(answer, label),
        })
    campaign.write_json(OUT / "scores.json", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["intent"]].append(row)
    campaign.write_json(OUT / "summary.json", {
        intent: decision_reader.summary(group) | {
            metric: sum(item[metric] for item in group)
            for metric in (
                "history_exposed", "matching_history_witnesses", "off_target_history_witnesses",
                "prompt_tokens", "completion_tokens", "microdollars",
            )
        } for intent, group in groups.items()
    })


if __name__ == "__main__":
    main()
