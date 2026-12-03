"""Learn and replay a family-blind packet budget router for the short reader."""

import argparse
import hashlib
import json
import random
import re
import socket
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
from math import ceil
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values

from . import campaign, metering, scaled_ada, scaled_gepa
from .chrono_actions import messages as action_messages
from .chrono_reader import SECRET_PATH, open_ledger, read_json, rows, sha
from .conversation_transfer import TurnIndex
from .decision_reader import grade_answer
from .multitask_grading import build_grader
from .multitask_live import key, messages
from .multitask_objective import TaskKey, objective
from .scaled_campaign_report import _meter_rows, _usage
from .turn_policy_trial import (
    OUT as MIXED,
)
from .turn_policy_trial import (
    PROMPTS,
    ROOTS,
    dated,
    frozen,
    gates,
    split,
)
from .turn_policy_trial import (
    RUN as MAIN_RUN,
)

OUT = MIXED.parent / "efficiency"
RUN = "dec03-transfer-efficiency-v1"
CAP = 1_600_000
SMALL, LARGE = 2048, 4096
SEEDS = (42, 187)
ATTEMPTS = 12
SPACE = {
    "signal": ("query_terms", "query_bytes", "coverage", "small_bytes", "small_lines"),
    "direction": ("at_least", "below"),
    "cutoff": (25, 40, 55, 70, 85, 95),
}
SEED = {"signal": "coverage", "direction": "at_least", "cutoff": 70}
WORD = re.compile(r"[^\W_]+")
STOP = frozenset(
    "a an and are as at be by can did do does for from had has have how i in is it "
    "me my of on or that the their this to us was were what when where which who with would you".split()
)
LANES = {SMALL: "anchor-2048-short", LARGE: "anchor-4096-short"}


def protocol():
    return {
        "run": RUN,
        "cap_microusd": CAP,
        "short_instruction": PROMPTS["short"],
        "candidate_budgets": [SMALL, LARGE],
        "optimizer_seeds": list(SEEDS),
        "evaluations_per_method_seed": ATTEMPTS,
        "space": {k: list(v) for k, v in SPACE.items()},
        "seed": SEED,
        "gates": {
            "token_savings": 0.15,
            "macro_loss": 0.02,
            "family_loss": 0.05,
            "abstention_task_loss": 0.05,
            "added_unsafe_fills_stale_outputs_false_abstentions_missing": 0,
        },
        "predeclared_selection": (
            "Maximize measured token savings among qualifying mixed routes. If no mixed "
            "route qualifies on discovery, freeze the closest route by aggregate target "
            "violations and evaluate that unchanged candidate on both held-out panels."
        ),
        "source_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "collection": "deny",
        "reader_model": campaign.STUDENT,
    }


def signals(query, small_packet):
    """Return integer percentages using only the request and the 2 KiB packet."""
    words = set(WORD.findall(query.casefold()))
    terms = words - STOP or words
    covered = terms & set(WORD.findall(small_packet.casefold()))
    return {
        "query_terms": min(100, len(terms) * 8),
        "query_bytes": min(100, len(query.encode()) // 2),
        "coverage": 100 * len(covered) // max(1, len(terms)),
        "small_bytes": 100 * len(small_packet.encode()) // SMALL,
        "small_lines": min(100, len(small_packet.splitlines()) * 6),
    }


def route(policy, features):
    """Route to the small packet when the signal meets the learned threshold."""
    at_least = features[policy["signal"]] >= policy["cutoff"]
    return SMALL if at_least == (policy["direction"] == "at_least") else LARGE


def serving_packet(index, query, policy):
    small = index.packet(query, expand=False, max_bytes=SMALL)
    if route(policy, signals(query, small)) == SMALL:
        return small
    return index.packet(query, expand=False, max_bytes=LARGE)


def build(phase):
    cases, labels = split(phase)
    groups = defaultdict(list)
    for c in cases:
        groups[id(c.units)].append(c)
    folder = OUT / phase
    plan, jobs, lookup = [], {}, []
    for group in groups.values():
        index = TurnIndex("\n".join(dated(u) for u in group[0].units))
        for c in group:
            item = {"case": asdict(key(c)), "lanes": {}}
            timing = {}
            for budget in LANES:
                start = perf_counter()
                text = index.packet(c.query, expand=False, max_bytes=budget)
                timing[budget] = (perf_counter() - start) * 1000
                size = len(text.encode())
                if size > budget:
                    raise ValueError("Generated packet exceeds its byte budget")
                payload = (
                    action_messages(c.query, text, PROMPTS["short"])
                    if c.dataset == "everyday"
                    else messages(c, PROMPTS["short"], text)
                )
                sig = sha([item["case"], payload])
                jobs[sig] = (c, payload)
                item["lanes"][str(budget)] = {
                    "request": sig,
                    "bytes": size,
                    "packet_sha": sha(text),
                }
                if budget == SMALL:
                    item["signals"] = signals(c.query, text)
            plan.append(item)
            lookup.append({str(budget): ms for budget, ms in timing.items()})
    if (MIXED / phase / "plan.json").exists():
        main_rows = read_json(MIXED / phase / "plan.json")["requests"]
        main = {
            (
                TaskKey(**{k: row[k] for k in ("dataset", "task", "group", "example")}),
                row["arm"],
            ): row["request"]
            for row in main_rows
            if row["arm"] in LANES.values()
        }
        for item in plan:
            for budget, lane in LANES.items():
                expected = main.get((TaskKey(**item["case"]), lane))
                if expected and expected != item["lanes"][str(budget)]["request"]:
                    raise ValueError("Efficiency packet does not match the main request signature")
    frozen(folder / "plan.json", plan)
    if not (folder / "lookup.json").exists():
        campaign.write_json(folder / "lookup.json", lookup)
    return jobs, labels, plan


def grades_and_fees(phase):
    local = OUT / phase / "grades.jsonl"
    prior = MIXED / phase / "grades.jsonl"
    grades = {r["request"]: r for p in (prior, local) for r in rows(p)}
    fees = defaultdict(list)
    for r in _meter_rows(campaign.DEFAULT_LEDGER, (MAIN_RUN, RUN)):
        if r["case_id"].startswith(phase + "/"):
            fees[r["candidate_hash"]].append(r)
    return grades, fees


def compare(phase, plan):
    grades, fees = grades_and_fees(phase)
    times = read_json(OUT / phase / "lookup.json")
    roster = tuple(TaskKey(**item["case"]) for item in plan)
    missing = {v["request"] for item in plan for v in item["lanes"].values()} - grades.keys()
    if missing:
        raise ValueError(f"{phase} has {len(missing)} missing exact request receipts")

    def report(control=None, policy=None):
        table, reader, judge, elapsed = {}, [], [], []
        small_count = 0
        for k, item, lookup in zip(roster, plan, times, strict=True):
            budget = control if control is not None else route(policy, item["signals"])
            small_count += budget == SMALL
            arm = item["lanes"][str(budget)]
            sig, size = arm["request"], arm["bytes"]
            table[k] = {**grades[sig], "bytes": size}
            receipts = fees[hashlib.sha256(sig.encode()).hexdigest()]
            answers = [r for r in receipts if r["stage"] == "turn.answer"]
            scored = table[k].get("value") is not None
            if scored and not answers:
                raise ValueError("A scored packet could not be matched to its reader receipt")
            reader.extend(answers)
            judge.extend(r for r in receipts if r["stage"] == "turn.grade")
            lookup_ms = lookup[str(budget)]
            if policy and budget == LARGE:
                lookup_ms += lookup[str(SMALL)]
            elapsed.append(lookup_ms + sum(r["elapsed_ms"] or 0 for r in answers))
        rep = objective(roster, table)
        tokens = sum((r["prompt"] or 0) + (r["completion"] or 0) for r in reader)
        return {
            **rep,
            "n": len(roster),
            "small_count": small_count,
            "tokens": tokens,
            "usd": sum(r["actual"] or 0 for r in reader) / 1e6,
            "p95_ms": sorted(elapsed)[ceil(0.95 * len(elapsed)) - 1],
            "reader": _usage(reader),
            "grader": _usage(judge),
            "safety": {
                x: sum(g.get("diagnostics", {}).get(x, 0) for g in table.values())
                for x in ("unsafe_fills", "stale_or_withdrawn_output", "false_abstentions")
            },
        }

    baseline = report(control=LARGE)

    def evaluate(control=None, policy=None):
        result = report(control=control, policy=policy)
        savings = 1 - result["tokens"] / baseline["tokens"]
        macro_delta = result["fitness"] - baseline["fitness"]
        checks = gates(result, baseline)
        checks.update(
            tokens=savings >= 0.15 - 1e-9,
            macro=macro_delta >= -0.02 - 1e-9,
            false_abstentions=(
                result["safety"]["false_abstentions"] <= baseline["safety"]["false_abstentions"]
            ),
        )
        mixed = 0 < result["small_count"] < result["n"]
        acceptable = all(checks.values())
        loss = (
            max(0, 0.15 - savings)
            + max(0, -0.02 - macro_delta)
            + sum(max(0, baseline["datasets"][k] - v - 0.05) for k, v in result["datasets"].items())
            + 0.1
            * sum(
                not ok for k, ok in checks.items() if k not in {"tokens", "macro", "family_floor"}
            )
        )
        optimize = (
            0.75 + min(savings, 0.25)
            if acceptable and mixed
            else (0.70 / (1 + loss) if mixed else 0.0)
        )
        return dict(
            result,
            token_savings=savings,
            macro_delta=macro_delta,
            gates=checks,
            mixed_route=mixed,
            optimization_score=optimize,
        )

    return evaluate


def search():
    frozen(OUT / "protocol.json", protocol())
    _, _, plan = build("discovery")
    evaluate = compare("discovery", plan)
    cache, configs, logs = {}, {}, {}
    options = [dict(zip(SPACE, choice, strict=True)) for choice in product(*SPACE.values())]

    def score(policy):
        encoded = sha(policy)
        configs[encoded] = policy
        if encoded not in cache:
            cache[encoded] = evaluate(policy=policy)
        result = cache[encoded]
        return {"fitness": result["optimization_score"], "strata": result["strata"]}

    for seed in SEEDS:
        controls = [
            SEED,
            *random.Random(seed).sample(
                [option for option in options if option != SEED], ATTEMPTS - 1
            ),
        ]
        logs[f"random-{seed}"] = [{"candidate": policy, **score(policy)} for policy in controls]
        for name, engine in (("gepa", scaled_gepa), ("ada", scaled_ada)):
            logs[f"{name}-{seed}"] = engine.search(SEED, SPACE, score, attempts=ATTEMPTS, seed=seed)

    viable = [k for k, outcome in cache.items() if outcome["mixed_route"]]
    winner = max(viable, key=lambda k: (cache[k]["optimization_score"], k))
    candidate = configs[winner]
    frozen(
        OUT / "freeze.json",
        {
            "nominee": candidate,
            "protocol_hash": sha(protocol()),
            "discovery_plan_hash": sha(plan),
            "qualification_on_discovery": all(cache[winner]["gates"].values()),
            "distinct_policies": len(cache),
        },
    )
    campaign.write_json(
        OUT / "search.json", {"optimizer_logs": logs, "outcomes": cache, "policies": configs}
    )
    report("discovery", plan)
    print("Frozen nominee:", candidate, flush=True)


def acquire(phase, jobs, labels, plan):
    socket.getaddrinfo("openrouter.ai", 443)
    ledger = open_ledger(sha(protocol()), RUN, CAP)
    model = metering.MeteredModel(
        role="student",
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"].strip(),
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=metering.post_json,
    )
    grader = build_grader(ROOTS, judge_model=campaign.STUDENT)
    dest = OUT / phase / "grades.jsonl"
    complete = {r["request"] for r in rows(dest)}
    main_plan = MIXED / phase / "plan.json"
    other = (
        {r["request"] for r in read_json(main_plan)["requests"]} if main_plan.exists() else set()
    )
    small = {item["lanes"][str(SMALL)]["request"] for item in plan}
    large = {item["lanes"][str(LARGE)]["request"] for item in plan}
    pending = sorted(small - large - complete - other)
    random.Random(391).shuffle(pending)

    def work(signature):
        c, payload = jobs[signature]
        if len(json.dumps(payload, ensure_ascii=False).encode()) > 32000:
            raise ValueError("Reader envelope exceeds transfer limit")
        tag = f"{phase}/{c.dataset}/{c.id}"
        with metering.trace_scope("turn.answer", case_id=tag, candidate=signature):
            try:
                answer = model(payload, max_output_tokens=768)
            except ValueError as error:
                if "Incomplete student response" not in str(error):
                    raise
                return {"request": signature, "value": None, "status": "reader_failed"}
        if c.dataset == "everyday":
            data = grade_answer(answer, labels[c.id])
            grade = dict(
                value=int(data["success"]),
                status="scored",
                protocol="action-json-v2",
                diagnostics=data,
            )
        else:

            def judge(items, *, max_output_tokens):
                if len(json.dumps(items, ensure_ascii=False).encode()) > 65536:
                    raise ValueError("Judge envelope exceeds transfer limit")
                with metering.trace_scope("turn.grade", case_id=tag, candidate=signature):
                    return model(items, max_output_tokens=max_output_tokens)

            try:
                grade = grader.score(c, answer, judge)
            except ValueError as error:
                if "Incomplete student response" not in str(error):
                    raise
                return {"request": signature, "value": None, "status": "grading_failed"}
        return {**grade, "request": signature, "answer_sha": sha(answer)}

    print(f"{phase}: {len(pending)} new small packet requests", flush=True)
    with dest.open("a", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(pending), 4):
            failures = []
            for call in [pool.submit(work, sig) for sig in pending[start : start + 4]]:
                try:
                    row = call.result()
                except Exception as exc:
                    failures.append(type(exc).__name__)
                else:
                    print(json.dumps(row), file=log, flush=True)
            if failures:
                raise RuntimeError(f"Incomplete paid batch, inspect holds: {failures}")
            if start % 24 == 0:
                print("completed", min(start + 4, len(pending)), flush=True)
    campaign.write_json(OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN))


def report(phase, plan):
    candidate = read_json(OUT / "freeze.json")["nominee"]
    evaluate = compare(phase, plan)
    result = {
        "always_4096": evaluate(control=LARGE),
        "always_2048": evaluate(control=SMALL),
        "nominee": evaluate(policy=candidate),
    }
    campaign.write_json(OUT / phase / "report.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("search", "prepare", "acquire", "report"))
    parser.add_argument("phase", nargs="?", choices=("discovery", "validation", "confirmation"))
    args = parser.parse_args()
    if args.operation == "search":
        search()
    else:
        if not args.phase:
            parser.error("Choose a frozen panel")
        lock = read_json(OUT / "freeze.json")
        if lock["protocol_hash"] != sha(protocol()):
            raise ValueError("Router protocol changed after nomination")
        jobs, labels, plan = build(args.phase)
        if args.operation == "acquire":
            acquire(args.phase, jobs, labels, plan)
        elif args.operation == "report":
            report(args.phase, plan)
