"""Run a metered answer-or-search reader on the frozen fresh second-lookup panel."""

import argparse
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from . import campaign, metering
from .multitask_controls import paired_comparison
from .multitask_grading import build_grader
from .multitask_live import SEED, dated_units, digest, key, messages
from .multitask_objective import TaskKey, objective
from .multitask_search import RetrievedEvidence, _History, _Request
from .second_lookup_live import get_panel

RUN = "dec03-active-lookup-fresh-v1"
CAP = 1_250_000
FIRST_BYTES = 1024
FINAL_BYTES = 3072
OUTPUT_TOKENS = 768
WORKERS = 2
PLAN = (
    "If the supplied records are enough, reply with ANSWER alone on the first line and "
    "your answer below it. If more records would materially improve the answer, reply "
    "with SEARCH alone on the first line and a single concise search query below it. "
    "Use names, events, or distinguishing phrases from the request and records to find "
    "missing evidence. You have one search. Reply without a code fence."
)
FINAL = "Give the final answer now using the supplied records."
SIGNATURE = SEED.encode() + "\n" + PLAN + "\n" + FINAL


def parse_route(response):
    tag, _, body = response.strip().partition("\n")
    if tag.strip() == "SEARCH":
        query = body.strip().split("\n", 1)[0][:256].strip()
        if query:
            return "search", query
    if tag.strip() == "ANSWER" and body.strip():
        return "direct", body.strip()
    return "unformatted", response.strip()


def initial_packet(case):
    request = _Request(case.query, _History(dated_units(case)))
    units, used = request.pack(SEED.program, FIRST_BYTES)
    return request, RetrievedEvidence(units, used)


def search_packet(request, first, query):
    """Fuse original and reformulated turn rankings and retain the initial evidence."""
    history = request.history
    reformulated = _Request(query, history)
    fused = defaultdict(float)
    for ranked in (request.rank(0), reformulated.rank(0)):
        for rank, (index, _) in enumerate(ranked, start=1):
            fused[index] += 1 / (60 + rank)
    initial = {id(unit) for unit in first.units}
    selected = {index for index, unit in enumerate(history.units) if id(unit) in initial}
    ids = set(first.ids)
    used = first.bytes_used
    for index in sorted(fused, key=lambda index: (-fused[index], index)):
        unit = history.units[index]
        size = request.sizes[index]
        if unit.id not in ids and used + size <= FINAL_BYTES:
            selected.add(index)
            ids.add(unit.id)
            used += size
    return RetrievedEvidence(tuple(history.units[index] for index in sorted(selected)), used)


def _ask(model, payload, stage, case_tag, *, output_tokens, payload_limit, reader):
    if len(json.dumps(payload, ensure_ascii=False).encode()) > payload_limit:
        raise ValueError("Request exceeds predeclared sample transfer limit")
    with metering.trace_scope(stage, case_id=case_tag, candidate=SIGNATURE):
        try:
            return model(payload, max_output_tokens=output_tokens)
        except ValueError as error:
            if not reader or not str(error).startswith("Incomplete student response"):
                raise
            return ""


def evaluate(case, model, grader):
    started = time.monotonic()
    case_tag = f"{case.split}/{case.dataset}/{case.id}"

    def read(stage, instructions, packet):
        return _ask(
            model,
            messages(case, SEED.instructions + "\n" + instructions, packet.text),
            stage,
            case_tag,
            output_tokens=OUTPUT_TOKENS,
            payload_limit=32000,
            reader=True,
        )

    request, first = initial_packet(case)
    route, answer = parse_route(read("active.plan", PLAN, first))
    packet = first
    final_bytes = 0
    if route == "search":
        packet = search_packet(request, first, answer)
        final_bytes = packet.bytes_used
        answer = read("active.final", FINAL, packet)
    ask_ms = round((time.monotonic() - started) * 1000)

    def judge(payload, *, max_output_tokens):
        return _ask(
            model,
            payload,
            "active.grade",
            case_tag,
            output_tokens=max_output_tokens,
            payload_limit=65536,
            reader=False,
        )

    grade = grader.score(case, answer, judge)
    receipt = {
        name: grade[name] for name in ("value", "metric", "protocol", "status", "judge_calls")
    }
    receipt.update(
        **asdict(key(case)),
        split=case.split,
        candidate=digest(SIGNATURE),
        arm="active",
        route=route,
        ask_ms=ask_ms,
        bytes=first.bytes_used + final_bytes,
        plan_bytes=first.bytes_used,
        final_bytes=final_bytes,
        gold_support_complete=set(case.support_ids) <= set(packet.ids)
        if case.support_ids
        else None,
        answer_sha256=digest(answer),
        packet_sha256=digest(packet.text),
    )
    return receipt


def _p95(values):
    if not values:
        return None
    return sorted(values)[(95 * len(values) + 99) // 100 - 1]


def _trials(folder, arm):
    fields = TaskKey.__dataclass_fields__
    path = folder / "trials.jsonl"
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {TaskKey(**{f: row[f] for f in fields}): row for row in rows if row["arm"] == arm}


def _calls(run, allowed, stages):
    path = campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(path, uri=True)) as db:
        rows = db.execute(
            """SELECT stage, case_id, prompt, completion, COALESCE(actual, held), elapsed_ms
               FROM calls JOIN optimization_usage USING(id) WHERE run=?""",
            (run,),
        ).fetchall()
    report = {}
    for stage in stages:
        matched = [row for row in rows if row[0] == stage and row[1] in allowed]
        report[stage] = {
            "calls": len(matched),
            "input_tokens": sum(row[2] or 0 for row in matched),
            "output_tokens": sum(row[3] or 0 for row in matched),
            "accounted_micros": sum(row[4] for row in matched),
            "provider_p95_ms": _p95([row[5] for row in matched if row[5] is not None]),
        }
    return report


def _case_tags(rows):
    return {f"{row['split']}/{row['dataset']}/{row['example']}" for row in rows}


def comparison(out, fixed):
    frozen = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    fixed_manifest = json.loads((fixed / "manifest.json").read_text(encoding="utf-8"))
    if frozen["panel"] != fixed_manifest["panel"] or frozen["model"] != fixed_manifest["model"]:
        raise ValueError("The controls must use the identical roster and reader")
    roster = tuple(TaskKey(**item) for item in frozen["panel"])
    active = _trials(out, "active")
    routes = {
        route: sum(row["route"] == route for row in active.values())
        for route in ("direct", "search", "unformatted")
    }
    report = {
        "active_quality": objective(roster, active),
        "active_completed": len(active),
        "routes": routes,
        "search_trigger_rate": routes["search"] / len(active) if active else None,
        "active_ask_p95_ms": _p95([row["ask_ms"] for row in active.values()]),
        "controls": {},
    }
    for arm in ("two", "four"):
        control = _trials(fixed, arm)
        matched = active.keys() & control.keys()
        allowed = _case_tags(active[item] for item in matched)
        paired = paired_comparison(roster, control, active)
        paired.update(
            active_stages=_calls(RUN, allowed, ("active.plan", "active.final", "active.grade")),
            fixed_stages=_calls(
                fixed_manifest["run"], allowed, (f"joint.answer.{arm}", f"joint.grade.{arm}")
            ),
            active_ask_p95_ms=_p95([active[item]["ask_ms"] for item in matched]),
            fixed_ask_p95_ms=_p95([control[item]["ask_ms"] for item in matched]),
            active_evidence_bytes=sum(active[item]["bytes"] for item in matched),
            fixed_evidence_bytes=sum(control[item]["bytes"] for item in matched),
        )
        report["controls"][arm] = paired
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, action="append", default=[])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--live", action="store_true")
    group.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        campaign.write_json(args.out / "comparison.json", comparison(args.out, args.fixed))
        return
    if not args.prior or not args.data_dir:
        parser.error("--prior and --data-dir are required for freezing and live execution")

    prior = json.loads((args.prior / "manifest.json").read_text(encoding="utf-8"))
    cases, audit = get_panel("fresh", args.data_dir, prior)
    if len(cases) != 48:
        raise ValueError("Active lookup requires the same fresh 48 questions")
    fixed = json.loads((args.fixed / "manifest.json").read_text(encoding="utf-8"))
    roster = [asdict(key(case)) for case in cases]
    if fixed["panel"] != roster or fixed["model"] != campaign.STUDENT:
        raise ValueError("The controls must use the identical roster and reader")
    manifest = {
        "run": RUN,
        "panel": roster,
        "model": campaign.STUDENT,
        "cap_micros": CAP,
        "limit_plan_bytes": FIRST_BYTES,
        "limit_final_bytes": FINAL_BYTES,
        "limit_cumulative_evidence_bytes": FIRST_BYTES + FINAL_BYTES,
        "output_limit": OUTPUT_TOKENS,
        "workers": WORKERS,
        "signature": SIGNATURE,
        "rule": "Compare native utility, paired reader cost and ask latency to fixed 2 and 4 KiB.",
        "code": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in (
                Path(__file__).name,
                "fresh_lookup_panel.py",
                "multitask_live.py",
                "multitask_search.py",
                "metering.py",
                "multitask_grading.py",
            )
        },
    }
    if args.freeze:
        args.out.mkdir(exist_ok=False, parents=True)
        campaign.write_json(args.out / "manifest.json", manifest)
        campaign.write_json(args.out / "audit.json", audit)
        return
    if json.loads((args.out / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError("Frozen active experiment has changed")
    grader = build_grader(args.data_dir, judge_model=campaign.STUDENT)
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER,
        RUN,
        CAP,
        digest(json.dumps(manifest, sort_keys=True)),
    )
    model = metering.MeteredModel(
        role="student",
        key=os.environ["OPENROUTER_API_KEY"],
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=metering.post_json,
    )
    lock = threading.Lock()
    jobs = list(cases)
    random.Random(8501).shuffle(jobs)

    def run(case):
        receipt = evaluate(case, model, grader)
        with lock, (args.out / "trials.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(receipt) + "\n")

    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(run, jobs))
    finally:
        campaign.write_json(
            args.out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )


if __name__ == "__main__":
    main()
