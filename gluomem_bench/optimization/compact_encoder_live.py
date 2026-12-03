"""Run approved paired reader comparisons with payload-verified control reuse."""

import argparse
import hashlib
import json
import math
import random
import socket
import sqlite3
from collections import defaultdict
from contextlib import closing
from statistics import fmean

from dotenv import dotenv_values

from . import campaign, decision_reader
from .action_transfer_resume import BoundedActionModel
from .chrono_reader import SECRET_PATH, open_ledger, read_json, sha
from .compact_encoder import OUT, PRIOR_INPUTS, PRIVATE
from .qmsum_live import JUDGE, READER, message
from .scale_transfer_data import STUDENT
from .scale_transfer_live import MC, acquire, answer_rows, paired, run_id, transport
from .scaled_campaign_report import _meter_rows
from .turn_policy_trial import frozen


def checksum(sig):
    return hashlib.sha256(sig.encode()).hexdigest()


def envelope(messages, limit):
    body = dict(
        model=STUDENT,
        messages=messages,
        max_tokens=limit,
        temperature=0,
        reasoning={"enabled": False},
        provider={
            "data_collection": "deny",
            "max_price": {
                "prompt": float(campaign.STUDENT_RATES.input),
                "completion": float(campaign.STUDENT_RATES.output),
                "request": 0,
            },
        },
    )
    return checksum(json.dumps(body, sort_keys=True))


def audited(rows, run, stage, jobs, limit):
    fees = {
        r["candidate_hash"]: r
        for r in _meter_rows(campaign.DEFAULT_LEDGER, (run,))
        if r["stage"] == stage
    }
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        digests = dict(
            db.execute(
                "SELECT candidate_hash,payload_hash FROM optimization_usage "
                "WHERE run=? AND stage=?",
                (run, stage),
            )
        )
    output = {}
    for sig in rows.keys() & jobs.keys():
        tag = checksum(sig)
        fee = fees[tag]
        if (
            fee["actual"] is None
            or fee["served_model"] != STUDENT
            or fee["case_id"] != jobs[sig][0]
            or digests[tag] != envelope(jobs[sig][1], limit)
        ):
            raise ValueError("Prior response and reader request do not match")
        output[tag] = fee
    return output


def judge_plan(rows, keys, answers):
    jobs, plans = {}, {}
    for row in rows:
        options = defaultdict(list)
        for arm in row["packets"]:
            a = answers[keys[row["id"], arm]]
            if a["status"] == "ok":
                options[a["answer"]].append(arm)
        ordered = sorted(options)
        random.Random(sha(["compact-judge", row["id"]])).shuffle(ordered)
        candidates = dict(zip("ABCDE"[: len(ordered)], ordered, strict=True))
        msg = message(
            JUDGE, dict(question=row["query"], reference=row["gold"], candidates=candidates)
        )
        sig = sha([row["id"], msg])
        if candidates:
            jobs[sig] = (row["id"], msg)
        plans[row["id"]] = (sig, {label: options[value] for label, value in candidates.items()})
    return jobs, plans


def summarize(results):
    arms = {
        a: {r["id"]: r for r in results if r["arm"] == a}
        for a in sorted({r["arm"] for r in results})
    }
    report = {}
    for a, rows in arms.items():
        gs, src, tasks = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in rows.values():
            gs[r["group"]].append(r["value"] or 0)
            tasks[r["task"]].append(r["value"] or 0)
            if r["coverage"] is not None:
                src[r["group"]].append(r["coverage"])
        report[a] = dict(
            n=len(rows),
            groups=len(gs),
            quality=fmean(map(fmean, gs.values())),
            tokens=sum(r["tokens"] for r in rows.values()),
            usd=sum(r["micros"] for r in rows.values()) / 1e6,
            p95_ms=sorted(r["ms"] for r in rows.values())[math.ceil(len(rows) * 0.95) - 1],
            missing=sum(r["value"] is None for r in rows.values()),
            source_f1=fmean(map(fmean, src.values())),
            by_task={t: fmean(v) for t, v in tasks.items()},
            comparisons={b: paired(rows, arms[b]) for b in ("mini4", "mini2") if b != a},
        )
    return report


def run(domain, intent=False):
    fresh = domain == "fresh"
    meeting = domain != "persona"
    if intent and meeting:
        raise ValueError("Intent experiment is registered for the preference corpus")
    experiment = "intent" if intent else "encoder"
    prior = "persona-profile" if intent else domain
    private = PRIVATE / "intent" if intent else PRIVATE
    out = OUT.parent / "intent" if intent else OUT
    rows = read_json(private / (domain + ".json"))
    frozen_hashes = read_json(out / (domain + "-packets.json"))
    limit = 320 if meeting else 16
    cap = 1_000_000
    run_name = f"dec03-compact-{experiment}-{domain}"
    jobs, keys = {}, {}
    if len(rows) != {"fresh": 39, "meetings": 145, "persona": 257}[domain] or len(
        {r["id"] for r in rows}
    ) != len(rows):
        raise ValueError("Roster exceeds approved panel")
    for r in rows:
        for a, p in r["packets"].items():
            if (
                len(p.encode()) > (2048 if a.endswith("2") else 4096)
                or sha(p) != frozen_hashes[r["id"]][a]
            ):
                raise ValueError("Invalid source packet")
            data = dict(question=r["query"], excerpts=p)
            if not meeting:
                data["options"] = dict(zip("ABCD", r["choices"], strict=True))
            msg = message(READER if meeting else MC, data)
            sig = sha([r["id"], msg])
            jobs[sig] = (r["id"], msg)
            keys[r["id"], a] = sig
    previous = (
        {}
        if fresh
        else {
            r["key"]: r
            for r in decision_reader.read_rows(PRIOR_INPUTS / (prior + ".reader.jsonl"))
            if r["key"] in jobs
        }
    )
    meters = {} if fresh else audited(previous, run_id(prior), prior + ".reader", jobs, limit)
    folder = out / domain
    todo = {k: v for k, v in jobs.items() if k not in previous}
    lock = dict(
        model=STUDENT,
        n=len(rows),
        cap_micros=cap,
        reader_limit=limit,
        all_jobs=sha(sorted(jobs)),
        new_jobs=sha(sorted(todo)),
        reuse=len(previous),
        evidence_manifest=sha(frozen_hashes),
        judge_prompt=sha(JUDGE) if meeting else None,
    )
    frozen(folder / "live-freeze.json", lock)
    socket.getaddrinfo("openrouter.ai", 443)
    ledger = open_ledger(sha(lock), run_name, cap)
    model = BoundedActionModel(
        role="student",
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
        model=STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=transport,
    )
    new = acquire(todo, domain, "reader", ledger, model, limit, cache_dir=private)
    meters.update(audited(new, run_name, domain + ".reader", todo, limit))
    answers = previous | new
    judgments, labels = {}, {}
    if meeting:
        judge, plan = judge_plan(rows, keys, answers)
        frozen(
            folder / "judge-freeze.json",
            dict(model=STUDENT, manifest=sha(sorted(judge)), n=len(judge)),
        )
        grades = acquire(judge, domain, "judge", ledger, model, 128, cache_dir=private)
        audited(grades, run_name, domain + ".judge", judge, 128)
        for id_, (sig, by_label) in plan.items():
            try:
                scores = json.loads(grades.get(sig, {}).get("answer", ""))
            except ValueError:
                scores = None
            out = {}
            if (
                isinstance(scores, dict)
                and scores.keys() == by_label.keys()
                and all(type(v) is int and 0 <= v <= 4 for v in scores.values())
            ):
                out = {arm: scores[k] for k, arms in by_label.items() for arm in arms}
            labels[id_] = (id_, {a: a for a in out})
            judgments[id_] = dict(answer=json.dumps(out))
    results = answer_rows(
        "meetings" if meeting else "persona", rows, keys, answers, judgments, labels, meters
    )
    campaign.write_json(folder / "answers.json", results)
    campaign.write_json(folder / "results.json", summarize(results))
    if intent:
        costs = read_json(out / "probes.json")
        adjusted = []
        for r in results:
            row = r.copy()
            if r["arm"].startswith("probe"):
                for key in ("tokens", "micros", "ms"):
                    row[key] += costs[r["id"]][key]
            adjusted.append(row)
        campaign.write_json(folder / "end-to-end.json", summarize(adjusted))
    campaign.write_json(
        folder / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, run_name)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("meetings", "persona", "fresh"))
    parser.add_argument("--intent", action="store_true")
    args = parser.parse_args()
    run(args.domain, args.intent)
