"""Run the frozen conversational retrieval pilot with the shared public reader."""

import argparse
import random
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from statistics import fmean, median, quantiles

from dotenv import dotenv_values

from . import campaign, metering
from .chrono_reader import SECRET_PATH, open_ledger, read_json, rows, sha
from .conversation_transfer import ARMS, BUDGET, OUT, PUBLIC, read_packets
from .multitask_grading import build_grader
from .multitask_live import SEED, LiveEvaluation, digest, key
from .multitask_objective import objective
from .scaled_outcomes import _Candidate
from .scaled_rank import BASE
from .unified_public import ROOTS, Packet, panel

RUN = "dec03-conversation-public-pilot-v1"
CAP = 1_150_000
LIVE = OUT / "live"
BASELINE = "native"
READER_ARMS = (BASELINE, *ARMS)


def prepare():
    cases, corpus, source_manifest, _ = panel()
    if read_json(PUBLIC / "freeze.json") != {**source_manifest, "corpus_hash": sha(corpus)}:
        raise ValueError("Public source roster changed")
    policy_manifest = read_json(OUT / "freeze.json")
    if policy_manifest["corpus_hash"] != sha(corpus):
        raise ValueError("Conversation source roster changed")
    packets = {BASELINE: read_packets(PUBLIC / "gluo/packets.jsonl")}
    packets.update({arm: read_packets(OUT / arm / "packets.jsonl") for arm in ARMS})
    canonical = {}
    for ident in cases:
        by_packet = {}
        for arm in READER_ARMS:
            if packets[arm].keys() != cases.keys():
                raise ValueError("Reader arms must cover the same roster")
            row = packets[arm][ident]
            if row["status"] != "ok" or len(row["text"].encode()) > BUDGET:
                raise ValueError("Packet is inadmissible for the shared reader")
            canonical[ident, arm] = by_packet.setdefault(row["text"], arm)
    manifest = {
        "run": RUN,
        "cap_microusd": CAP,
        "model": campaign.STUDENT,
        "provider_data_collection": "deny",
        "candidate": asdict(SEED),
        "byte_budget": BUDGET,
        "reader_output_tokens": 768,
        "source": policy_manifest,
        "packets": {
            ident: {
                arm: {
                    "sha256": digest(packets[arm][ident]["text"]),
                    "read_from": canonical[ident, arm],
                }
                for arm in READER_ARMS
            }
            for ident in cases
        },
    }
    LIVE.mkdir(parents=True, exist_ok=True)
    path = LIVE / "freeze.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Live pilot freeze changed")
    campaign.write_json(path, manifest)
    return cases, packets, canonical, manifest


def execute(cases, packets, canonical, ledger):
    grader = build_grader(ROOTS, judge_model=campaign.STUDENT)
    model = metering.MeteredModel(
        role="student",
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"].strip(),
        client=metering.post_json,
        ledger=ledger,
    )
    by_key = {key(case): ident for ident, case in cases.items()}
    candidate = _Candidate(SEED.instructions, BASE)
    evaluators = {}
    for arm in READER_ARMS:
        path = LIVE / arm
        path.mkdir(exist_ok=True)

        def pack(case, _, arm=arm):
            return Packet(packets[arm][by_key[key(case)]]["text"])

        evaluators[arm] = LiveEvaluation(
            model, grader, path, packet_factory=pack, arm=arm, record_failures=True
        )

    def run(job):
        ident, arm = job
        return evaluators[arm].score_one(candidate, cases[ident], digest(arm + candidate.encode()))[
            1
        ]

    jobs = [item for item, arm in canonical.items() if item[1] == arm]
    random.Random(7129).shuffle(jobs)
    previous = {}
    failure_counts = Counter()
    for arm in READER_ARMS:
        for row in rows(LIVE / arm / "trials.jsonl"):
            name = (row["dataset"], row["example"], arm)
            previous[name] = row
            if row["status"] in {"reader_failed", "grading_failed"}:
                failure_counts[name] += row.get("failure_type") != "gaierror"
    recoverable = set()
    with closing(ledger.connect()) as db, db:
        for ident, arm in jobs:
            case = cases[ident]
            name = (case.dataset, case.id, arm)
            last = previous.get(name, {})
            failure = last.get("failure_type")
            if last.get("status") not in {"reader_failed", "grading_failed"}:
                continue
            attempts = db.execute(
                """SELECT id, status FROM optimization_usage
                   WHERE run=? AND case_id=? AND stage IN (?, ?)""",
                (
                    RUN,
                    f"{case.split}/{case.dataset}/{case.id}",
                    f"joint.answer.{arm}",
                    f"joint.grade.{arm}",
                ),
            ).fetchall()
            if failure == "gaierror" and len(attempts) == 1 and attempts[0][1] == "pending":
                row_id = attempts[0][0]
                db.execute("UPDATE calls SET actual=0 WHERE id=?", (row_id,))
                db.execute(
                    """UPDATE optimization_usage SET status='pre_dispatch_dns_failure',
                       accounting='no_request' WHERE id=?""",
                    (row_id,),
                )
                recoverable.add(name)
            elif failure_counts[name] < 2 and all(status != "pending" for _, status in attempts):
                recoverable.add(name)
    pending = [
        (ident, arm)
        for ident, arm in jobs
        if (cases[ident].dataset, cases[ident].id, arm) not in previous
        or (cases[ident].dataset, cases[ident].id, arm) in recoverable
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, len(pending), 4):
            results = list(pool.map(run, pending[start : start + 4]))
            if len(results) == 4 and all(r["status"] == "reader_failed" for r in results):
                raise RuntimeError("Repeated reader failures; inspect settled usage and holds")


def read_usage(ledger):
    with closing(ledger.connect()) as db:
        db.row_factory = sqlite3.Row
        raw = db.execute(
            """SELECT id, stage, case_id, elapsed_ms, prompt AS input_tokens,
               completion AS output_tokens, actual AS cost_microusd, held AS held_microusd,
               status, accounting FROM calls JOIN optimization_usage USING(id)
               WHERE run=? ORDER BY id""",
            (RUN,),
        ).fetchall()
    grouped = defaultdict(list)
    for record in raw:
        item = dict(record)
        stage, arm = item.pop("stage").rsplit(".", 1)
        grouped[item.pop("case_id"), arm].append(
            {"phase": "grade" if stage == "joint.grade" else "reader", **item}
        )
    return grouped


def paired_deltas(questions, arm, control):
    deltas = []
    for pair in questions.values():
        first = pair["arms"][arm]["value"]
        base = pair["arms"][control]["value"]
        delta = first - base if first is not None and base is not None else None
        pair["arms"][arm]["delta_vs_" + control] = delta
        if delta is not None:
            deltas.append(delta)
    return {
        "complete_pairs": len(deltas),
        "wins": sum(d > 0 for d in deltas),
        "ties": sum(d == 0 for d in deltas),
        "losses": sum(d < 0 for d in deltas),
        "mean_paired_delta": fmean(deltas) if deltas else None,
    }


def latency_summary(paired):
    result = {}
    for arm in READER_ARMS:
        timings = defaultdict(list)
        for pair in paired.values():
            row = pair["arms"][arm]
            timings["retrieval_ms"].append(row["retrieval_ms"])
            if row["reader_elapsed_ms"] is not None:
                timings["reader_ms"].append(row["reader_elapsed_ms"])
            judge_ms = [
                r["elapsed_ms"]
                for r in row["requests"]
                if r["phase"] == "grade" and r["elapsed_ms"] is not None
            ]
            if judge_ms:
                timings["grade_ms"].append(sum(judge_ms))
        result[arm] = {
            name: {
                "count": len(ms),
                "median": median(ms),
                "p95": quantiles(ms, n=100, method="inclusive")[94] if len(ms) > 1 else ms[0],
            }
            for name, ms in timings.items()
        }
    return result


def report(cases, packets, canonical, ledger):
    records = {
        arm: {(r["dataset"], r["example"]): r for r in rows(LIVE / arm / "trials.jsonl")}
        for arm in READER_ARMS
    }
    usage = read_usage(ledger)
    paired = {}
    utility = {}
    accounting = {}
    prior = read_json(PUBLIC / "public-scores.json")
    for arm in READER_ARMS:
        grades = {}
        accounting[arm] = defaultdict(lambda: defaultdict(int))
        for ident, case in cases.items():
            source_arm = canonical[ident, arm]
            result = records[source_arm].get((case.dataset, case.id), {})
            grade = grades[key(case)] = {
                **result,
                "gold_support_complete": None,
                "status": result.get("status", "missing"),
            }
            requests = usage[f"{case.split}/{case.dataset}/{case.id}", source_arm]
            for request in requests:
                totals = accounting[arm][request["phase"]]
                if request["status"] == "pre_dispatch_dns_failure":
                    if arm == source_arm:
                        totals["pre_dispatch_dns_failures"] += 1
                    continue
                totals["standalone_requests"] += 1
                for field in ("input_tokens", "output_tokens", "cost_microusd", "elapsed_ms"):
                    amount = request[field] or 0
                    totals["standalone_" + field] += amount
                    if arm == source_arm:
                        totals["actual_" + field] += amount
                if request["cost_microusd"] is None:
                    totals["standalone_pending_microusd"] += request["held_microusd"]
                    if arm == source_arm:
                        totals["actual_pending_microusd"] += request["held_microusd"]
                if arm == source_arm:
                    totals["actual_requests"] += 1
            paired.setdefault(ident, {"case": asdict(key(case)), "arms": {}})["arms"][arm] = {
                "value": grade.get("value"),
                "status": grade["status"],
                "failure_type": grade.get("failure_type"),
                "reader_result_from": source_arm,
                "retrieval_ms": packets[arm][ident]["latency_ms"],
                "reader_elapsed_ms": grade.get("ask_ms"),
                "packet_bytes": len(packets[arm][ident]["text"].encode()),
                "requests": requests,
            }
        utility[arm] = objective(tuple(grades), grades)

    pair_summary = {arm: paired_deltas(paired, arm, BASELINE) for arm in ARMS}
    pair_summary["expanded_vs_unexpanded"] = paired_deltas(paired, "expanded", "unexpanded")
    competitors = {
        arm: {
            name: prior[arm][name]
            for name in ("fitness", "datasets", "pooled_question_mean", "worst_dataset", "missing")
        }
        for arm in ("gluo", "mem0", "cognee")
    }
    historical_by_case = {
        arm: {
            (r["dataset"], r["example"]): r.get("value")
            for r in rows(PUBLIC / "graded" / arm / "trials.jsonl")
        }
        for arm in competitors
    }
    for ident, case in cases.items():
        pair = paired[ident]
        pair["historical_utility"] = {
            arm: values.get((case.dataset, case.id)) for arm, values in historical_by_case.items()
        }
    for arm in READER_ARMS:
        pair_summary.setdefault(arm, {})["fitness_delta_vs_historical"] = {
            historical: utility[arm]["fitness"] - scores["fitness"]
            for historical, scores in competitors.items()
        }
    campaign.write_json(
        LIVE / "results.json",
        {
            "utility": utility,
            "paired": pair_summary,
            "usage_by_arm": accounting,
            "latency_by_arm": latency_summary(paired),
            "historical_comparison": competitors,
            "questions": paired,
            "ledger": campaign.budget_report(campaign.DEFAULT_LEDGER, RUN),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "live", "report"))
    args = parser.parse_args()
    cases, packets, canonical, manifest = prepare()
    if args.stage != "freeze":
        ledger = open_ledger(sha(manifest), RUN, CAP)
        try:
            if args.stage == "live":
                execute(cases, packets, canonical, ledger)
        finally:
            report(cases, packets, canonical, ledger)
