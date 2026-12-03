"""Preregister, run, and report paired native answer outcomes for the frozen retriever."""

import argparse
import hashlib
import json
import random
import socket
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import asdict
from statistics import fmean, quantiles

from dotenv import dotenv_values

from . import campaign, metering
from .chrono_reader import SECRET_PATH, open_ledger, rows, sha
from .multitask_grading import build_grader
from .multitask_live import SEED, SOURCES, key, messages
from .scale_retrieval_panels import OUT
from .scale_retrieval_study import load_panels, prepare, read, write
from .scaled_campaign_report import _meter_rows
from .unified_public import ROOTS
from .unified_search import ABSTENTION_TASKS

CAP = 4_000_000
RUN = "dec03-scale-retrieval-confirmation-v1"
MAX_OUTPUT = 768
ARMS = ("candidate", "char_density", "best_turns")


def plans():
    freeze = read("freeze.json")
    cases = load_panels()["confirmation"]
    if Counter(c.dataset for c in cases) != dict.fromkeys(SOURCES, 48):
        raise ValueError("Expected 192 approved questions, 48 per public corpus")
    entries, jobs = [], {}
    for c, item in prepare(cases):
        packets = item.controls | {"candidate": item.packet(freeze["candidate"])}
        for arm in ARMS:
            packet = packets[arm]
            payload = messages(c, SEED.instructions, packet)
            identity = asdict(key(c))
            n = len(packet.encode())
            if n > 4096:
                raise ValueError("Public packet exceeds 4096 bytes")
            signature = sha([identity, payload])
            entries.append(identity | {"arm": arm, "request": signature, "packet_bytes": n})
            jobs[signature] = c, payload
    plan = {
        "freeze": sha(freeze),
        "control": "char_density",
        "strongest_prior": "Character-density topped the prior matched family macro",
        "secondary_control": "best_turns",
        "model": campaign.STUDENT,
        "max_packet_bytes": 4096,
        "cap_microusd": CAP,
        "requests": entries,
        "unique_requests": len(jobs),
    }
    path = OUT / "answer-plan.json"
    if path.exists():
        if read(path.name) != plan:
            raise ValueError("Frozen answer plan changed")
    else:
        write(path.name, plan)
    return plan, jobs


def acquire():
    plan, jobs = plans()
    socket.getaddrinfo("openrouter.ai", 443)
    ledger = open_ledger(sha(plan), RUN, CAP)
    student = metering.MeteredModel(
        role="student",
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=metering.post_json,
    )
    grader = build_grader(ROOTS, judge_model=campaign.STUDENT)

    def do(signature):
        case, payload = jobs[signature]
        tag = f"confirmation/{case.dataset}/{case.id}"

        def invoke(items, max_output_tokens, stage):
            if len(json.dumps(items, ensure_ascii=False).encode()) > 65536:
                raise ValueError("Public grading or reader envelope exceeds transfer limit")
            with metering.trace_scope(stage, case_id=tag, candidate=signature):
                return student(items, max_output_tokens=max_output_tokens)

        try:
            answer = invoke(payload, MAX_OUTPUT, "scale-retrieval.answer")
        except ValueError as error:
            if "Incomplete student response" not in str(error):
                raise
            return {"request": signature, "value": None, "status": "reader_failed"}

        def judge(items, *, max_output_tokens):
            return invoke(items, max_output_tokens, "scale-retrieval.grade")

        grade = grader.score(case, answer, judge)
        return {k: grade[k] for k in ("value", "status", "metric", "protocol", "judge_calls")} | {
            "request": signature,
            "answer_sha": sha(answer),
        }

    destination = OUT / "answer-grades.jsonl"
    completed = {row["request"] for row in rows(destination)}
    completed_hashes = {hashlib.sha256(sig.encode()).hexdigest() for sig in completed}
    if any(
        row["candidate_hash"] not in completed_hashes
        for row in _meter_rows(campaign.DEFAULT_LEDGER, (RUN,))
    ):
        raise ValueError("Dispatched rows lack terminal grades. Reconcile before resume.")
    pending = sorted(jobs.keys() - completed)
    random.Random(20261203).shuffle(pending)
    print(f"Native confirmation: {len(jobs)} unique requests, {len(pending)} remaining", flush=True)
    with destination.open("a", encoding="utf-8") as log, ThreadPoolExecutor(9) as pool:
        for offset in range(0, len(pending), 18):
            batch = pending[offset : offset + 18]
            futures = {pool.submit(do, sig): sig for sig in batch}
            terminal = set()
            failures = []
            for future in as_completed(futures):
                signature = futures[future]
                try:
                    result = future.result()
                except RuntimeError as error:
                    result = {
                        "request": signature,
                        "value": None,
                        "status": "transport_failure",
                        "reason": str(error),
                    }
                    failures.append(signature)
                print(json.dumps(result), file=log, flush=True)
                terminal.add(signature)
            print(f"{offset + len(terminal)}/{len(pending)} dispatched", flush=True)
            if failures:
                raise RuntimeError("Transport failure recorded. Inspect ledger before continuing.")


def cluster_statistics(records, *, draws=3000, seed=391):
    cells = defaultdict(lambda: defaultdict(list))
    for row in records:
        cells[row["task"]][row["group"]].append(row["delta"])
    if not cells:
        return {"delta": None, "ci95": None, "groups": 0}
    means = {
        task: {g: fmean(values) for g, values in groups.items()} for task, groups in cells.items()
    }
    groups = sorted({g for task_groups in means.values() for g in task_groups})
    randomizer = random.Random(seed)
    samples = []
    for _ in range(draws):
        weights = {g: randomizer.expovariate(1) for g in groups}
        samples.append(
            fmean(
                sum(weights[g] * d for g, d in task_groups.items())
                / sum(weights[g] for g in task_groups)
                for task_groups in means.values()
            )
        )
    ci = quantiles(samples, n=40)
    return {
        "delta": fmean(fmean(v.values()) for v in means.values()),
        "ci95": [ci[0], ci[-1]],
        "groups": len(groups),
        "degenerate_groups": len(groups) < 2,
        "draws": samples,
    }


def analyze():
    plan = read("answer-plan.json")
    grades = {row["request"]: row for row in rows(OUT / "answer-grades.jsonl")}
    traces = defaultdict(list)
    for row in _meter_rows(campaign.DEFAULT_LEDGER, (RUN,)):
        traces[row["candidate_hash"]].append(row)
    indexed = defaultdict(dict)
    stats = defaultdict(Counter)
    status = defaultdict(Counter)
    latencies = defaultdict(list)
    protocols = defaultdict(set)
    for record in plan["requests"]:
        request = record["request"]
        grade = grades.get(request, {"status": "pending", "value": None})
        arm = record["arm"]
        status[arm][grade["status"]] += 1
        ledger_key = hashlib.sha256(request.encode()).hexdigest()
        stats[arm]["evidence_bytes"] += record["packet_bytes"]
        for receipt in traces[ledger_key]:
            stage = receipt["stage"].split(".")[-1]
            stats[arm][f"{stage}_usd_micros"] += receipt["actual"] or 0
            stats[arm][f"{stage}_tokens"] += (receipt["prompt"] or 0) + (receipt["completion"] or 0)
            stats[arm][f"{stage}_calls"] += 1
            if stage == "answer" and receipt["elapsed_ms"] is not None:
                latencies[arm].append(receipt["elapsed_ms"])
        identity = tuple(record[field] for field in ("dataset", "task", "group", "example"))
        indexed[identity][arm] = grade["value"]
        if grade["value"] is not None:
            protocols[identity].add((grade["metric"], grade["protocol"]))
    if any(len(values) != 1 for values in protocols.values()):
        raise ValueError("Native metric or rubric changed across arms within a question")
    if len(grades) != plan["unique_requests"]:
        raise ValueError("Complete the frozen answer panel before reporting")
    grades_by_arm = {arm: defaultdict(lambda: defaultdict(list)) for arm in ARMS}
    for (family, task, group, _), scores in indexed.items():
        for arm, value in scores.items():
            grades_by_arm[arm][family, task][group].append(value or 0)
    utilities = {}
    for arm, cells in grades_by_arm.items():
        family_values = {
            family: fmean(
                fmean(fmean(vals) for vals in groups.values())
                for (dataset, _), groups in cells.items()
                if family == dataset
            )
            for family in SOURCES
        }
        utilities[arm] = {"families": family_values, "macro": fmean(family_values.values())}
    comparisons = {}
    for control in ARMS[1:]:
        reports = {}
        for complete in (False, True):
            by_family = defaultdict(list)
            for (family, task, group, example), scores in indexed.items():
                a, b = scores["candidate"], scores[control]
                if not complete or a is not None and b is not None:
                    by_family[family].append(
                        {
                            "task": task,
                            "group": group,
                            "example": example,
                            "delta": (a or 0) - (b or 0),
                        }
                    )
            deltas = {}
            for family, data in sorted(by_family.items()):
                seed = int(hashlib.sha256(family.encode()).hexdigest()[:8], 16)
                stat = cluster_statistics(data, seed=seed)
                deltas[family] = stat | {
                    "n": len(data),
                    "wins_ties_losses": [
                        sum((r["delta"] > 0) - (r["delta"] < 0) == d for r in data)
                        for d in (1, 0, -1)
                    ],
                    "abstention": {
                        "n": len(abstain),
                        "delta": fmean(r["delta"] for r in abstain) if abstain else None,
                    }
                    if (
                        abstain := [
                            r
                            for r in data
                            if r["task"] in ABSTENTION_TASKS or r["example"].endswith("_abs")
                        ]
                    )
                    else None,
                }
            macro = fmean(r["delta"] for r in deltas.values()) if deltas else None
            samples = [value.pop("draws") for value in deltas.values()]
            ci = quantiles(map(fmean, zip(*samples, strict=True)), n=40) if samples else []
            reports["complete_pairs" if complete else "missing_zero"] = {
                "families": deltas,
                "macro_delta": macro,
                "ci95": [ci[0], ci[-1]] if ci else None,
            }
        comparisons[control] = reports
    exposure = {
        (r["dataset"], r["task"], r["group"], r["example"]): r
        for records in read("exposure-audit.json")["records"].values()
        for r in records
    }
    freshness = {}
    for scope, flag in (
        ("unseen_history", "prior_answer_history"),
        ("strictly_unseen_local_id", "prior_local_artifact_id"),
    ):
        freshness[scope] = {}
        for control in ARMS[1:]:
            selected = [
                ((scores["candidate"] or 0) - (scores[control] or 0), identity[0])
                for identity, scores in indexed.items()
                if not exposure[identity][flag]
            ]
            freshness[scope][control] = {
                family: {"questions": len(delta), "delta_question_mean": fmean(delta)}
                for family in sorted({family for _, family in selected})
                if (delta := [value for value, dataset in selected if dataset == family])
            }
    usage = {
        "actual_microusd": sum(row["actual"] or 0 for rs in traces.values() for row in rs),
        "outstanding_microusd": sum(
            row["held"] for rs in traces.values() for row in rs if row["actual"] is None
        ),
        "calls": sum(map(len, traces.values())),
    }
    write(
        "answer-report.json",
        {
            "questions": len(indexed),
            "unique_graded": len(grades),
            "usage": usage,
            "arm_usage_including_shared_receipts": stats,
            "statuses": status,
            "comparisons": comparisons,
            "absolute_utilities_missing_zero": utilities,
            "freshness_subgroups_missing_zero": freshness,
            "reader_p95_ms": {
                arm: quantiles(values, n=100)[94]
                for arm, values in latencies.items()
                if len(values) > 1
            },
        },
    )


def audit_receipts():
    from .passage_fusion_trial import reader_digest

    plan, jobs = plans()
    checks = {
        hashlib.sha256(sig.encode()).hexdigest(): reader_digest(payload)
        for sig, (_, payload) in jobs.items()
    }
    uri = campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        receipts = db.execute(
            """SELECT usage.candidate_hash, usage.payload_hash, calls.actual
               FROM optimization_usage AS usage JOIN calls USING (id)
               WHERE usage.run=? AND usage.stage='scale-retrieval.answer'""",
            (RUN,),
        ).fetchall()
    unmatched = [
        (signature, digest) for signature, digest, _ in receipts if checks.get(signature) != digest
    ]
    if unmatched or len({signature for signature, _, _ in receipts}) != len(checks):
        raise ValueError("Reader payload receipts did not cover the frozen plan")
    write(
        "reader-receipt-audit.json",
        {
            "plan_sha256": sha(plan),
            "expected_reader_requests": len(checks),
            "metered_reader_calls": len(receipts),
            "settled_reader_calls": sum(actual is not None for _, _, actual in receipts),
            "unexpected_hashes": len(unmatched),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["plan", "acquire", "report", "audit"])
    {"plan": plans, "acquire": acquire, "report": analyze, "audit": audit_receipts}[
        parser.parse_args().phase
    ]()
