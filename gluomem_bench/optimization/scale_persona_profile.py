"""Test whether a user's own preference statements help personalize new requests."""

import argparse
import itertools
import re
import socket
from collections import defaultdict
from statistics import fmean

import numpy as np
from dotenv import dotenv_values

from . import campaign
from .action_transfer_resume import BoundedActionModel
from .chrono_reader import SECRET_PATH, open_ledger, read_json, sha
from .qmsum_live import message
from .scale_transfer_data import OUT, PRIVATE, STUDENT, History, coverage, persona_data
from .scale_transfer_live import (
    EVIDENCE_READER,
    MC,
    acquire,
    answer_rows,
    paired,
    run_id,
    transport,
)
from .scaled_campaign_report import _meter_rows
from .turn_policy_trial import frozen

DOMAIN = "persona-profile"
FOLDER = OUT / DOMAIN
PREFERENCE = re.compile(
    r"\b(?:I (?:usually|always|never|prefer|enjoy|like|avoid|love|hate|tend|find|value)"
    r"|I['’]m (?:allergic|sensitive)|my (?:favorite|favourite|usual|preference)"
    r"|for me|works (?:best|better) for me)\b",
    re.I,
)
PROGRAMS = list(itertools.product((0.0, 0.3, 0.7), (0.0, 0.2, 0.5), (0.0, 0.3)))


def prepare():
    baseline = read_json(OUT / "persona/protocol.json")
    frozen(
        FOLDER / "protocol.json",
        dict(
            control=(
                "Original direct lexical reader; compare existing identical case and choice orders."
            ),
            settings=[list(p) for p in PROGRAMS],
            dev=baseline["dev"],
            held=baseline["held"],
            cap=4096,
            selection=(
                "Mean development persona annotated source-span F1. Earliest setting wins ties."
            ),
            status="Follow-up after viewing original held aggregate; these groups are reused.",
        ),
    )
    groups = persona_data()
    results = defaultdict(list)
    rows = []
    programs_to_try = PROGRAMS
    for split in ("dev", "held"):
        for gid in baseline[split]:
            group = groups[gid]
            if group["history_hash"] != baseline["roster"][gid]["source_hash"]:
                raise ValueError("Input history changed")
            history = History(group, None, "persona")  # Vectors are pinned by content hash.
            own = np.array([group["rows"][i].startswith("user:") for i in history.parents])
            explicit = np.array([bool(PREFERENCE.search(text)) for text in history.text]) & own
            by_policy = defaultdict(list)
            for i, case in enumerate(group["cases"]):
                lex, sem = history.rank(case, i)
                for policy in programs_to_try:
                    speaker, preference, neighbor = policy
                    rank = (0.35 * lex + 0.65 * sem) * (1 + speaker * own) + preference * explicit
                    packet, ids = history.packet((rank, sem), (0, neighbor, 0), 4096)
                    support = coverage(group, case, history, ids)
                    if split == "dev":
                        by_policy[policy].append(support)
                    else:
                        rows.append(
                            {
                                k: case[k]
                                for k in ("id", "group", "query", "choices", "gold", "task")
                            }
                            | dict(
                                phase=split,
                                packets={"profile": packet},
                                evidence={"profile": support},
                            )
                        )
            for policy, scores in by_policy.items():
                results[policy].append(fmean(scores))
        if split == "dev":
            winner = max(PROGRAMS, key=lambda p: fmean(results[p]))
            programs_to_try = [winner]
            frozen(
                FOLDER / "selection.json",
                dict(winner=list(winner), scores={str(p): fmean(v) for p, v in results.items()}),
            )
    frozen(PRIVATE / (DOMAIN + ".json"), rows)
    frozen(FOLDER / "packets.json", {r["id"]: sha(r["packets"]["profile"]) for r in rows})


def live(explained=False):
    experiment = DOMAIN + "-explained" if explained else DOMAIN
    folder = OUT / experiment
    limit = 128 if explained else 16
    rows = read_json(PRIVATE / (DOMAIN + ".json"))
    control = {r["id"]: r for r in read_json(PRIVATE / "persona.json") if r["phase"] == "held"}
    packets = read_json(FOLDER / "packets.json")
    if (
        not 0 < len(rows) <= 400
        or len(rows) != len(control)
        or {r["id"] for r in rows} != set(control)
        or set(packets) != set(control)
    ):
        raise ValueError("Roster differs from approved comparison")
    jobs, keys = {}, {}
    for r in rows:
        case = control[r["id"]]
        if any(r[k] != case[k] for k in ("choices", "gold", "group", "query", "task", "phase")):
            raise ValueError("Reference case or option order differs")
        packet = r["packets"]["profile"]
        if packets[r["id"]] != sha(packet) or len(packet.encode()) > 4096:
            raise ValueError("Evidence drift or overflow")
        msg = message(
            EVIDENCE_READER if explained else MC,
            dict(
                question=r["query"],
                excerpts=packet,
                options=dict(zip("ABCD", r["choices"], strict=True)),
            ),
        )
        sig = sha([r["id"], msg])
        jobs[sig] = (r["id"], msg)
        keys[r["id"], "profile"] = sig
    lock = dict(model=STUDENT, cap_micros=350000, limit=limit, manifest=sha(sorted(jobs)))
    frozen(folder / "live-freeze.json", lock)
    socket.getaddrinfo("openrouter.ai", 443)
    ledger = open_ledger(sha(lock), run_id(experiment), lock["cap_micros"])
    model = BoundedActionModel(
        role="student",
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
        model=STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=transport,
    )
    responses = acquire(jobs, experiment, "reader", ledger, model, limit)
    fees = {
        r["candidate_hash"]: r for r in _meter_rows(campaign.DEFAULT_LEDGER, (run_id(experiment),))
    }
    results = answer_rows("persona", rows, keys, responses, {}, {}, fees, explained)
    campaign.write_json(folder / "answers.json", results)
    table = {r["id"]: r for r in results}
    comparisons = {}
    for arm in ("lexical", "semantic", "compact", "oracle", "empty"):
        ref = {
            r["id"]: r
            for r in read_json(
                OUT / ("persona-explained" if explained else "persona") / "answers.json"
            )
            if r["phase"] == "held" and r["arm"] == arm
        }
        comparisons[arm] = paired(table, ref)
    group_scores = defaultdict(list)
    for row in results:
        group_scores[row["group"]].append(row["value"] or 0)
    campaign.write_json(
        folder / "results.json",
        dict(
            n=len(results),
            groups=len(group_scores),
            group_accuracy=fmean(map(fmean, group_scores.values())),
            comparisons=comparisons,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "live"))
    parser.add_argument("--explained", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        live(args.explained)
