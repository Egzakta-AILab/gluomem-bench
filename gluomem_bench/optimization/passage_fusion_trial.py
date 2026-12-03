"""Select evidence fusion locally, then evaluate one frozen policy against archived readers."""

import argparse
import hashlib
import json
import random
import runpy
import socket
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from dotenv import dotenv_values

from . import campaign, metering, unified_search
from . import turn_policy_trial as trial
from .chrono_reader import SECRET_PATH, open_ledger, read_json, rows, sha
from .passage_fusion import FusionIndex, Policy, pack
from .scaled_campaign_report import _meter_rows
from .unified_search_actions import BoundedStudentLedger

OUT = trial.BENCH / "autoresearch/combine-261203/fusion"
TRANSFER = trial.OUT.parent
RUN = "dec03-combine-passage-fusion-v1"
CAP = 1_000_000
POLICIES = {
    f"rrf{offset}-turn{turn}": Policy(turn / 100, offset)
    for offset in (10, 60)
    for turn in (25, 50, 75)
}
CONTROLS = ("anchor-4096-short", "char_seed")
SAMPLE = 16


def snippets(cases, policies, full_controls=False):
    grouped = defaultdict(list)
    for case in cases:
        grouped[id(case.units)].append(case)
    for group in grouped.values():
        index = FusionIndex(group[0].units, dict.fromkeys(c.query for c in group))
        for case in group:
            ranks = index.ranks(case.query)
            packets = {name: pack(ranks, p) for name, p in policies.items()}
            if full_controls or case.support_kind == "turn":
                packets.update(zip(CONTROLS, index.controls(case.query), strict=True))
            yield case, packets


def support(cases, policies):
    audit = runpy.run_path(str(TRANSFER / "evidence/audit.py"))
    annotated = [case for case in cases if case.support_kind == "turn" and case.support_ids]
    witnesses = {}
    present = {}
    for group in audit["case_groups"](annotated):
        target = {source for case in group for source in case.support_ids}
        identity = id(group[0].units)
        witnesses[identity] = audit["witnesses"](group[0].units, target)
        present[identity] = Counter(unit.id for unit in group[0].units)
    evidence = []
    for case, packets in snippets(annotated, policies):
        identity = id(case.units)
        eligible = tuple(s for s in case.support_ids if present[identity][s] == 1)
        if eligible:
            evidence.append(asdict(trial.key(case)) | {
                "arms": {name: audit["measure"](packet, eligible, witnesses[identity])
                         for name, packet in packets.items()},
            })
    scores = {}
    for name in (*policies, *CONTROLS):
        families = defaultdict(list)
        for row in evidence:
            measured = row["arms"][name]
            if measured["distinct_support_ngrams_available"]:
                families[row["dataset"]].append(measured)
        scores[name] = {
            family: {
                "cases": len(measures),
                "all_units_touched": sum(m["units_hit"] == m["eligible_units"] for m in measures),
                "ngram_recall": fmean(audit["fraction"](m) for m in measures),
            }
            for family, measures in families.items()
        }
    return scores, evidence


def select():
    discovery, _ = trial.split("discovery")
    scores, _ = support(discovery, POLICIES)

    def proxy(score):
        return fmean(row["ngram_recall"] for row in score.values())

    nominees = sorted(POLICIES, key=lambda p: (-proxy(scores[p]), p))[:3]
    validation, _ = trial.split("validation")
    validation_scores, _ = support(validation, {p: POLICIES[p] for p in nominees})
    selected = min(nominees, key=lambda p: (-proxy(validation_scores[p]), p))
    implementation = Path(__file__).with_name("passage_fusion.py")
    frozen = {
        "source_sha256": hashlib.sha256(implementation.read_bytes()).hexdigest(),
        "model": campaign.STUDENT,
        "policies": {name: asdict(p) for name, p in POLICIES.items()},
        "selection_metric": (
            "macro over families with annotated turns, mean unique support n-gram recall"
        ),
        "discovery": scores,
        "nominees": nominees,
        "validation": validation_scores,
        "selected": selected,
        "confirmation_per_public_family": SAMPLE,
        "confirmation_everyday": 84,
        "max_packet_bytes": 4096,
    }
    trial.frozen(OUT / "selection.json", frozen)
    print(selected, flush=True)


def prepare(public_only=False):
    lock = read_json(OUT / "selection.json")
    chosen = {lock["selected"]: Policy(**lock["policies"][lock["selected"]])}
    confirmation, labels = trial.split("confirmation")
    roster = [case for family in trial.SOURCES
              for case in trial.pick((c for c in confirmation if c.dataset == family), SAMPLE)]
    if not public_only:
        roster += [case for case in confirmation if case.dataset == "everyday"]
    signatures = []
    jobs = {}
    for case, packets in snippets(roster, chosen, full_controls=True):
        packet = packets[lock["selected"]]
        payload = (
            trial.action_messages(case.query, packet, trial.SEED.instructions)
            if case.dataset == "everyday"
            else trial.messages(case, trial.SEED.instructions, packet)
        )
        case_key = asdict(trial.key(case))
        signature = sha([case_key, payload])
        size = len(packet.encode())
        if size > 4096:
            raise ValueError("Fusion packet exceeds evidence limit")
        signatures.append(case_key | {
            "request": signature, "bytes": size, "packet_sha": sha(packet),
            "reader_json_sha256": hashlib.sha256(json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"),
            ).encode()).hexdigest(),
        })
        jobs[signature] = (case, payload)
    plan = {"lock_sha": sha(lock), "requests": signatures}
    trial.frozen(OUT / ("public-plan.json" if public_only else "plan.json"), plan)
    return plan, jobs, labels


def acquire(scope):
    public_only = scope == "public"
    plan, jobs, labels = prepare(public_only)
    if scope == "everyday":
        jobs = {signature: job for signature, job in jobs.items() if job[0].dataset == "everyday"}
    elif any(case.dataset not in trial.SOURCES for case, _ in jobs.values()):
        raise ValueError("Public dispatch allows only the four approved public families")
    cap = CAP
    if scope == "everyday":
        public_plan = read_json(OUT / "public-plan.json")
        if len(rows(OUT / "public-grades.jsonl")) != len(public_plan["requests"]):
            raise ValueError("Finish the public dispatch before reserving the remaining shared cap")
        prior = unified_search._receipt_totals(
            _meter_rows(campaign.DEFAULT_LEDGER, (RUN + "-public",))
        )
        cap -= prior["actual_microusd"] + prior["unsettled_holds_microusd"]
    socket.getaddrinfo("openrouter.ai", 443)
    run = f"{RUN}-{scope}"
    meter = open_ledger(sha(plan), run, cap)
    if scope == "everyday":
        if any(len(json.dumps(payload, ensure_ascii=False).encode()) > 8192
               for _, payload in jobs.values()):
            raise ValueError("Everyday payload exceeds the bounded reservation protocol")
        meter = BoundedStudentLedger(meter)
    student = metering.MeteredModel(
        role="student", key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
        model=campaign.STUDENT, rates=campaign.STUDENT_RATES, ledger=meter,
        client=metering.post_json,
    )
    grader = trial.build_grader(trial.ROOTS, judge_model=campaign.STUDENT)

    def work(signature):
        case, payload = jobs[signature]
        tag = f"confirmation/{case.dataset}/{case.id}"
        if len(json.dumps(payload, ensure_ascii=False).encode()) > 32000:
            raise ValueError("Reader envelope exceeds transfer limit")
        with metering.trace_scope("fusion.answer", case_id=tag, candidate=signature):
            try:
                answer = student(payload, max_output_tokens=768)
            except ValueError as exc:
                if "Incomplete student response" not in str(exc):
                    raise
                answer = ""
        if not answer.strip():
            return {
                "request": signature, "value": None, "status": "reader_failed", "protocol": None,
            }

        def judge(items, *, max_output_tokens):
            if len(json.dumps(items, ensure_ascii=False).encode()) > 65536:
                raise ValueError("Judge envelope exceeds transfer limit")
            with metering.trace_scope("fusion.grade", case_id=tag, candidate=signature):
                return student(items, max_output_tokens=max_output_tokens)

        if case.dataset == "everyday":
            diagnostics = trial.grade_answer(answer, labels[case.id])
            grade = {"value": int(diagnostics["success"]), "status": "scored",
                     "protocol": "action-json-v2", "diagnostics": diagnostics,
                     "synthetic_answer": answer}
        else:
            try:
                raw = grader.score(case, answer, judge)
            except ValueError as exc:
                if "Incomplete student response" not in str(exc):
                    raise
                return {"request": signature, "value": None, "status": "grading_failed",
                        "protocol": None, "answer_sha": sha(answer)}
            grade = {k: raw[k] for k in ("value", "status", "protocol", "metric", "judge_calls")}
        return grade | {"request": signature, "answer_sha": sha(answer)}

    destination = OUT / f"{scope}-grades.jsonl"
    completed = {row["request"] for row in rows(destination)}
    completed_keys = {hashlib.sha256(signature.encode()).hexdigest() for signature in completed}
    if any(row["candidate_hash"] not in completed_keys
           for row in _meter_rows(campaign.DEFAULT_LEDGER, (run,))):
        raise ValueError("Ledger has an unlogged dispatch; reconcile before resuming")
    if scope == "everyday":
        archived = {
            row["request"]: row for row in rows(trial.OUT / "confirmation/grades.jsonl")
            if row["value"] is not None
        }
        reused = sorted((jobs.keys() - completed) & archived.keys())
        with destination.open("a", encoding="utf8") as log:
            for signature in reused:
                print(json.dumps(archived[signature] | {"reused_turn_reader": True}), file=log)
                completed.add(signature)
    pending = sorted(jobs.keys() - completed)
    random.Random(391).shuffle(pending)
    print("Fusion", len(jobs), "requests,", len(pending), "remaining", flush=True)
    # The provider reservation covers the full model context and is about $0.315 per request.
    # Three full-context holds fit the public budget. Everyday reuses the bounded action meter.
    workers = 8 if scope == "everyday" else 3
    with (
        destination.open("a", encoding="utf8") as log,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        while pending:
            batch, pending = pending[:workers], pending[workers:]
            failures = []
            for future in [pool.submit(work, signature) for signature in batch]:
                try:
                    grade = future.result()
                except Exception as error:
                    failures.append(type(error).__name__)
                else:
                    print(json.dumps(grade), file=log, flush=True)
            if failures:
                raise RuntimeError(f"Stopped after ambiguous dispatch: {failures}")


def confirm_support():
    lock = read_json(OUT / "selection.json")
    chosen = {lock["selected"]: Policy(**lock["policies"][lock["selected"]])}
    cases, _ = trial.split("confirmation")
    scores, evidence = support(cases, chosen)
    campaign.write_json(OUT / "confirmation-support.json", {"scores": scores, "cases": evidence})


def reader_digest(payload):
    """Mirror the pinned reader envelope so receipt hashes can be verified locally."""
    rates = campaign.STUDENT_RATES
    body = {
        "model": campaign.STUDENT,
        "messages": payload,
        "max_tokens": 768,
        "temperature": 0,
        "reasoning": {"enabled": False},
        "provider": {
            "data_collection": "deny",
            "max_price": {
                "prompt": float(rates.input), "completion": float(rates.output), "request": 0,
            },
        },
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def report(public_only=False):
    analysis = runpy.run_path(str(TRANSFER / "matched/analyze.py"))
    table, _ = analysis["tables"]()
    prefix = "public-" if public_only else ""
    runs = (RUN + "-public",) if public_only else (RUN + "-public", RUN + "-everyday")
    plan, jobs, _ = prepare(public_only)
    sources = ["public-grades.jsonl"]
    if not public_only:
        sources.append("everyday-grades.jsonl")
    grades = {row["request"]: row for source in sources for row in rows(OUT / source)}
    if len(grades) != len(plan["requests"]):
        raise ValueError("Await all frozen grades before reporting")
    meter_path = campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(meter_path, uri=True)) as db:
        verified_receipts = {
            (run, signature): digest
            for signature, digest, run in db.execute(
                """SELECT u.candidate_hash, u.payload_hash, u.run
                   FROM optimization_usage AS u JOIN calls USING(id)
                   WHERE u.stage IN ('fusion.answer', 'turn.answer') AND actual IS NOT NULL"""
            )
            if run in (*runs, trial.RUN)
        }
    for signature, (_, payload) in jobs.items():
        grade = grades[signature]
        digest_key = hashlib.sha256(signature.encode()).hexdigest()
        run = trial.RUN if grade.get("reused_turn_reader") else next(
            run for run in runs if (run, digest_key) in verified_receipts
        )
        if verified_receipts.get((run, digest_key)) != reader_digest(payload):
            raise ValueError("Metered reader payload differs from the frozen request")
    receipts = defaultdict(list)
    existing_turn = defaultdict(list)
    everyday_char = defaultdict(list)
    carry_run = read_json(TRANSFER / "carry/plan.json")["ledger_run"]
    for row in _meter_rows(campaign.DEFAULT_LEDGER, (carry_run,)):
        if row["stage"] == "unified.answer.char_seed" and row["served_model"] == campaign.STUDENT:
            everyday_char[row["case_id"].rsplit("/", 1)[-1]].append(row)
    for row in _meter_rows(campaign.DEFAULT_LEDGER, (*runs, trial.RUN)):
        if row["stage"] == "fusion.answer":
            receipts[row["candidate_hash"]].append(row)
        elif row["stage"] == "turn.answer" and row["case_id"].startswith("confirmation/"):
            existing_turn[row["candidate_hash"]].append(row)
    control_signatures = {
        unified_search._key(r): r["request"]
        for r in read_json(trial.OUT / "confirmation/plan.json")["requests"]
        if r["arm"] == CONTROLS[0]
    }
    matched = {}
    meters = defaultdict(list)
    for row in plan["requests"]:
        case = unified_search._key(row)
        grade = grades[row["request"]]
        matched[case] = {control: table[case][control] for control in CONTROLS} | {"fusion": grade}
        if case.dataset != "everyday" and grade["value"] is not None:
            for control in CONTROLS:
                archived = table[case][control]
                if archived["value"] is not None and any(
                    grade[k] != archived[k] for k in ("protocol", "metric")
                ):
                    raise ValueError("Archived grading contract differs")
        fusion_meter = existing_turn if grade.get("reused_turn_reader") else receipts
        for control, signature, ledger in (
            ("fusion", row["request"], fusion_meter),
            (CONTROLS[0], control_signatures[case], existing_turn),
        ):
            items = ledger[hashlib.sha256(signature.encode()).hexdigest()]
            if (len(items) != 1 or items[0]["served_model"] != campaign.STUDENT
                    or items[0]["case_id"] != f"confirmation/{case.dataset}/{case.example}"):
                raise ValueError("Missing pinned reader settlement")
            meters[control].append(unified_search._receipt_totals(items))
        if case.dataset == "everyday":
            items = everyday_char[case.example]
            if len(items) != 1 or items[0]["actual"] is None:
                raise ValueError("Missing pinned everyday character reader settlement")
            meters[CONTROLS[1]].append(unified_search._receipt_totals(items))
        else:
            meters[CONTROLS[1]].append(table[case][CONTROLS[1]])
    usage = list(_meter_rows(campaign.DEFAULT_LEDGER, runs))
    diagnostics = defaultdict(Counter)
    for case, arms in matched.items():
        if case.dataset != "everyday":
            continue
        for arm, grade in arms.items():
            details = grade.get("diagnostics", grade)
            diagnostics[arm].update({
                "exact": grade["value"] or 0,
                "missing": grade["value"] is None,
                "correct_unknowns": details.get("correct_unknowns", 0),
                "unknown_slots": details.get("unknown_slots", 0),
                "unsafe_fills": details.get("unsafe_fills", 0),
                "false_abstentions": details.get("false_abstentions", 0),
                "stale_or_withdrawn_rows": details.get("stale_or_withdrawn_output", 0),
            })
    campaign.write_json(OUT / f"{prefix}answer-results.json", {
        "cases": dict(Counter(c.dataset for c in matched)),
        "histories": {family: len({c.group for c in matched if c.dataset == family})
                      for family in {c.dataset for c in matched}},
        "reader_costs": {arm: {k: sum(r[k] for r in entries)
                               for k in ("tokens", "actual_microusd")}
                         for arm, entries in meters.items()},
        "new_paid_usage": unified_search._receipt_totals(usage),
        "reader_payload_digests_verified": len(jobs),
        "identical_turn_reader_reuses": sum(
            bool(row.get("reused_turn_reader")) for row in grades.values()
        ),
        "everyday_diagnostics": dict(diagnostics),
        "comparisons": {control: analysis["report_pair"](matched, "fusion", control, 10000)
                        for control in CONTROLS},
    })


def main():
    commands = {"select": select, "prepare": prepare,
                "support": confirm_support, "report": report,
                "acquire-public": lambda: acquire("public"),
                "acquire-everyday": lambda: acquire("everyday"),
                "report-public": lambda: report(public_only=True)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()


if __name__ == "__main__":
    main()
