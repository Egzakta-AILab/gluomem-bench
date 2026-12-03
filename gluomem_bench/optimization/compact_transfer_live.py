"""Score the frozen compact evidence composition with the original native answers and graders."""

import hashlib
import json
import random
import socket
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, quantiles
from time import perf_counter

from dotenv import dotenv_values

from . import campaign, decision_reader, metering
from . import compact_transfer as composition
from . import scale_retrieval_live as historical
from .chrono_reader import SECRET_PATH, open_ledger, rows, sha
from .multitask_live import SEED, SOURCES, key, messages
from .multitask_objective import TaskKey, objective
from .passage_fusion_trial import reader_digest
from .turn_policy_trial import frozen

OUT = composition.OUT
RUN = "dec03-compact-composition-transfer-v1"
CAP = 1_200_000
ARMS = ("composed", "char_2k", "char_4k_archive")
STAGE_ANSWER = "compact-transfer.answer"
STAGE_GRADE = "compact-transfer.grade"


def build():
    design = composition.freeze_design()
    choice = decision_reader.read(OUT / "freeze.json")
    if choice["design"] != sha(design):
        raise ValueError("Frozen discovery design differs")
    old_plan = historical.read("answer-plan.json")
    old_receipt_audit = historical.read("reader-receipt-audit.json")
    cases = composition.prior.load_panels()["confirmation"]
    if Counter(c.dataset for c in cases) != dict.fromkeys(SOURCES, 48):
        raise ValueError("Expected the previously approved 192 questions")
    plan, jobs = [], {}
    expected = {
        (r["dataset"], r["example"]): r["request"]
        for r in old_plan["requests"]
        if r["arm"] == "char_density"
    }
    exposure = {
        (r["dataset"], r["example"]): r
        for group in historical.read("exposure-audit.json")["records"].values()
        for r in group
    }
    prior_keys = {r["request"] for r in old_plan["requests"]}
    for c, item in composition.prepare(cases):
        start = perf_counter()
        candidate = item.packet(choice["candidate"])
        compose_ms = item.local_ms + (perf_counter() - start) * 1000
        identity = asdict(key(c))
        reference = composition.prior.witness(c)
        for arm, packet, local in zip(
            ARMS,
            (candidate, item.char, item.prior_char),
            (compose_ms, item.char_ms, None),
            strict=True,
        ):
            size = len(packet.encode())
            if size > (4096 if arm == "char_4k_archive" else composition.BUDGET):
                raise ValueError("Evidence packet exceeded its frozen byte budget")
            payload = messages(c, SEED.instructions, packet)
            request = sha([identity, payload])
            if arm == "char_4k_archive" and request != expected[c.dataset, c.id]:
                raise ValueError("Prior char-density control reader input changed")
            jobs[request] = (c, payload)
            prior_exposure = exposure[c.dataset, c.id]
            plan.append(
                identity
                | {
                    "arm": arm,
                    "packet_bytes": size,
                    "request": request,
                    "prior_exact_job": request in prior_keys,
                    "prior_answer_history": prior_exposure["prior_answer_history"],
                    "prior_local_artifact_id": prior_exposure["prior_local_artifact_id"],
                    "proxy": composition.prior.evaluate(packet, reference) if reference else None,
                    "local_ms": local,
                }
            )
    signature = {
        "source": decision_reader.digest_file(Path(__file__)),
        "selection": sha(choice),
        "model": campaign.STUDENT,
        "reader_output": historical.MAX_OUTPUT,
        "cap": CAP,
        "prior_plan": sha(old_plan),
        "prior_receipt_audit": sha(old_receipt_audit),
        "plan": sha([{k: v for k, v in entry.items() if k != "local_ms"} for entry in plan]),
    }
    frozen(OUT / "dispatch.json", signature)
    campaign.write_json(OUT / "plan.json", plan)
    return signature, plan, jobs


class BoundedStudent(metering.MeteredModel):
    def __call__(self, messages, *, max_output_tokens):
        size = len(json.dumps(messages, ensure_ascii=False).encode())
        if size > 65536:
            raise ValueError("Approved native reader or scorer envelope exceeded")
        rates = campaign.STUDENT_RATES
        model = metering.MeteredModel(
            role=self.role,
            key=self.key,
            model=self.model,
            ledger=self.ledger,
            client=self.client,
            rates=metering.Rates(rates.input, rates.output, 8 * size + 8192),
        )
        return model(messages, max_output_tokens=max_output_tokens)


def acquire(signature, jobs):
    def transport(url, body, credential):
        if (
            url != "https://openrouter.ai/api/v1/chat/completions"
            or body["model"] != campaign.STUDENT
            or body["provider"]["data_collection"] != "deny"
        ):
            raise ValueError("Unexpected provider route or data collection")
        return metering.post_json(url, body, credential)

    ledger = open_ledger(sha(signature), RUN, CAP)
    model = BoundedStudent(
        role="student",
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=transport,
    )
    grader = historical.build_grader(historical.ROOTS, judge_model=campaign.STUDENT)
    path = OUT / "new-grades.jsonl"
    existing = {row["request"]: row for row in rows(path)}
    paid = historical._meter_rows(campaign.DEFAULT_LEDGER, (RUN,))
    existing_hashes = {hashlib.sha256(request.encode()).hexdigest() for request in existing}
    if (
        {r["candidate_hash"] for r in paid} != existing_hashes
        or existing.keys() - jobs.keys()
        or any(r["actual"] is None for r in paid)
    ):
        raise ValueError("Reconcile unmatched original calls before continuing")

    def run(request):
        case, payload = jobs[request]
        tag = f"confirmation/{case.dataset}/{case.id}"

        def invoke(items, max_output_tokens, stage):
            with metering.trace_scope(stage, case_id=tag, candidate=request):
                return model(items, max_output_tokens=max_output_tokens)

        try:
            answer = invoke(payload, historical.MAX_OUTPUT, STAGE_ANSWER)
        except ValueError as exc:
            if not str(exc).startswith("Incomplete student response; usage charged"):
                raise
            return {"request": request, "value": None, "status": "reader_failed"}

        def judge(items, *, max_output_tokens):
            return invoke(items, max_output_tokens, STAGE_GRADE)

        grade = grader.score(case, answer, judge)
        return {k: grade[k] for k in ("value", "status", "metric", "protocol", "judge_calls")} | {
            "request": request,
            "answer_sha": sha(answer),
        }

    pending = sorted(jobs.keys() - existing.keys())
    random.Random(20261203).shuffle(pending)
    print("new unique reader inputs", len(pending), flush=True)
    with ThreadPoolExecutor(12) as pool:
        for offset in range(0, len(pending), 12):
            errors = []
            futures = [pool.submit(run, request) for request in pending[offset : offset + 12]]
            for future in as_completed(futures):
                try:
                    record = future.result()
                except Exception as exc:
                    errors.append(exc)
                    continue
                decision_reader.append(path, record)
                existing[record["request"]] = record
            if errors:
                raise errors[0]
            if offset % 60 == 0 or offset + 12 >= len(pending):
                print("metered responses", len(existing), flush=True)
    return existing


def exact_archive(plan, jobs):
    request_map = {entry["request"] for entry in plan if entry["prior_exact_job"]}
    grades = {
        row["request"]: row
        for row in rows(historical.OUT / "answer-grades.jsonl")
        if row["request"] in request_map
    }
    digest = {
        hashlib.sha256(request.encode()).hexdigest(): reader_digest(jobs[request][1])
        for request in request_map
    }
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        proven = {
            candidate
            for candidate, receipt in db.execute(
                "SELECT candidate_hash, payload_hash FROM calls JOIN optimization_usage USING(id) "
                "WHERE run=? AND stage='scale-retrieval.answer' AND actual IS NOT NULL",
                (historical.RUN,),
            )
            if candidate in digest and receipt == digest[candidate]
        }
    if proven != digest.keys() or request_map != grades.keys():
        raise ValueError("Unverified historical reader reuse")
    return grades


def analyze(plan, grades):
    receipts = defaultdict(list)
    for receipt in historical._meter_rows(campaign.DEFAULT_LEDGER, (historical.RUN, RUN)):
        receipts[receipt["candidate_hash"]].append(receipt)
    by_arm = defaultdict(list)
    for entry in plan:
        sig = entry["request"]
        grade = grades[sig]
        fees = receipts[hashlib.sha256(sig.encode()).hexdigest()]
        if any(fee["served_model"] != campaign.STUDENT or fee["actual"] is None for fee in fees):
            raise ValueError("Reader or judge receipt outside contracted provider")
        read = [fee for fee in fees if fee["stage"].endswith(".answer")]
        if len(read) != 1:
            raise ValueError("Expected a single exact reader receipt")
        item = (
            entry
            | grade
            | {
                "reader_ms": read[0]["elapsed_ms"],
                "reader_cost": read[0]["actual"],
                "reader_tokens": read[0]["prompt"] + read[0]["completion"],
                "judge_cost": sum(fee["actual"] for fee in fees if fee not in read),
                "judge_calls": len(fees) - 1,
            }
        )
        by_arm[entry["arm"]].append(item)
    result = {}
    for arm, records in by_arm.items():
        grades_by_key = {
            TaskKey(r["dataset"], r["task"], r["group"], r["example"]): r for r in records
        }
        native = objective(tuple(grades_by_key), grades_by_key)
        by_task = defaultdict(list)
        for row in records:
            if row["proxy"]:
                by_task[row["dataset"], row["task"]].append(row["proxy"])
        result[arm] = {
            "native": native,
            "statuses": dict(Counter(r["status"] for r in records)),
            "proxy": composition.prior.aggregate(by_task),
            "reader_microdollars": sum(r["reader_cost"] for r in records),
            "judge_microdollars": sum(r["judge_cost"] for r in records),
            "reader_tokens": sum(r["reader_tokens"] for r in records),
            "reader_p95_ms": quantiles([r["reader_ms"] for r in records], n=100)[94],
            "local_p95_ms": quantiles([r["local_ms"] for r in records], n=100)[94]
            if records[0]["local_ms"] is not None
            else None,
            "mean_bytes": fmean(r["packet_bytes"] for r in records),
        }
    comparisons = {}
    for arm in ARMS[1:]:
        paired = list(zip(by_arm["composed"], by_arm[arm], strict=True))
        assert all(a["example"] == b["example"] for a, b in paired)
        data = defaultdict(list)
        for a, b in paired:
            data[a["dataset"]].append(
                {
                    "task": a["task"],
                    "group": a["group"],
                    "delta": (a["value"] or 0) - (b["value"] or 0),
                }
            )
        families = {family: historical.cluster_statistics(rs) for family, rs in data.items()}
        draws = [v.pop("draws") for v in families.values()]
        ci = quantiles(map(fmean, zip(*draws, strict=True)), n=40)
        comparisons[arm] = {
            "families": families,
            "macro_ci95": [ci[0], ci[-1]],
            "macro_delta": fmean(v["delta"] for v in families.values()),
            "new_to_original_archive_history": subgroup(paired, "prior_answer_history"),
            "id_absent_before_original_archive": subgroup(paired, "prior_local_artifact_id"),
            "proxy_win_answer_loss": sum(
                a["proxy"] is not None
                and a["proxy"][0] > b["proxy"][0]
                and (a["value"] or 0) < (b["value"] or 0)
                for a, b in paired
            ),
            "proxy_loss_answer_win": sum(
                a["proxy"] is not None
                and a["proxy"][0] < b["proxy"][0]
                and (a["value"] or 0) > (b["value"] or 0)
                for a, b in paired
            ),
            "wins_losses": [
                sum((a["value"] or 0) > (b["value"] or 0) for a, b in paired),
                sum((a["value"] or 0) < (b["value"] or 0) for a, b in paired),
            ],
        }
    campaign.write_json(OUT / "scores.json", by_arm)
    campaign.write_json(OUT / "summary.json", {"arms": result, "comparisons": comparisons})


def subgroup(paired, flag):
    return (
        {"count": len(delta), "mean_delta": fmean(delta) if delta else None}
        if (delta := [(a["value"] or 0) - (b["value"] or 0) for a, b in paired if not a[flag]])
        else {"count": 0, "mean_delta": None}
    )


def main():
    signature, plan, jobs = build()
    old = exact_archive(plan, jobs)
    new = {request: item for request, item in jobs.items() if request not in old}
    socket.getaddrinfo("openrouter.ai", 443)
    try:
        fresh = acquire(signature, new)
    finally:
        campaign.write_json(
            OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )
    if new.keys() != fresh.keys():
        raise ValueError("Incomplete frozen roster")
    analyze(plan, old | fresh)
    campaign.write_json(
        OUT / "calls.json",
        {
            "new_reader_inputs": len(new),
            "exact_archived_inputs": len(old),
            "total_arm_rows": len(plan),
        },
    )


if __name__ == "__main__":
    main()
