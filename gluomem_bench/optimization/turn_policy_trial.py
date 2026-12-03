"""Cross-family trial of turn selection, packet size and reader instructions."""

import argparse
import hashlib
import itertools
import json
import random
import socket
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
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
from .multitask_live import SEED, SOURCES, key, messages
from .multitask_objective import TaskKey, objective
from .scaled_campaign_report import _meter_rows
from .scaled_panels import build_panels
from .scaled_reader_reflection import _reader_prompt, _teacher
from .unified_public import BENCH, ROOTS, dated
from .unified_search import ABSTENTION_TASKS
from .unified_search_actions import chronology

OUT = BENCH / "autoresearch/transfer-261203/mixed"
FRESH = OUT.parent / "fresh"
OLDER = BENCH / "autoresearch/chrono-product-261203"
SPACE = {"window": ["anchor", "neighbor"], "bytes": [2048, 4096], "reader": ["short", "scope"]}
BASE = {"window": "anchor", "bytes": 4096, "reader": "short"}
PROMPTS = {
    "short": SEED.instructions,
    "scope": (
        "Answer the request using records for the same subject, occasion and time. "
        "Apply explicit choices in the request to the fields they change. Keep other supported "
        "details. If a required detail is unknown, follow the requested missing-value format."
    ),
}
RUN = "dec03-transfer-mixed-turn-v1"


def name(policy):
    return f"{policy['window']}-{policy['bytes']}-{policy['reader']}"


_settings = (dict(zip(SPACE, values, strict=True)) for values in itertools.product(*SPACE.values()))
POLICIES = {name(policy): policy for policy in _settings}


def frozen(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path) != obj:
            raise ValueError(f"Frozen input changed at {path}")
    else:
        campaign.write_json(path, obj)


def pick(cases, limit):
    chosen, tasks, groups = [], Counter(), Counter()
    candidates = list(cases)
    while candidates and len(chosen) < limit:
        case = min(
            candidates, key=lambda c: (tasks[c.task], groups[c.group], sha([c.dataset, c.id]))
        )
        candidates.remove(case)
        chosen.append(case)
        tasks[case.task] += 1
        groups[case.group] += 1
    return chosen


def split(phase):
    offset, per_family, everyday = {
        "discovery": (1, 12, 24),
        "validation": (2, 24, 36),
        "confirmation": (3, 112, 10000),
    }[phase]
    public = build_panels(ROOTS, BENCH)[offset]
    roster = [
        c
        for family in SOURCES
        for c in pick((x for x in public if x.dataset == family), per_family)
    ]
    directory = FRESH if phase == "confirmation" else OLDER
    stem = "train" if phase == "discovery" else "holdout"
    path = directory / (stem + ".json")
    actions = tuple(chronology(path))
    return roster + pick(actions, everyday), read_json(directory / (stem + "-gold.json"))


def protocol():
    return {
        "version": 1,
        "model": campaign.STUDENT,
        "configurations": POLICIES,
        "prompts": PROMPTS,
        "index_sha256": hashlib.sha256(
            Path(__file__).with_name("conversation_transfer.py").read_bytes()
        ).hexdigest(),
        "panel_sizes": {"discovery": [12, 24], "validation": [24, 36], "confirmation": [112, 84]},
        "search": {
            "seeds": [42, 187],
            "evaluations_per_seed": 5,
            "controls": ["gepa", "ada", "random"],
        },
        "decision": (
            "Maximize 80% equal-family macro + 20% worst family. Validation eligibility: higher "
            "robust utility, no family or abstention task down >5 points, no added unsupported "
            "fills or stale outputs, no more than +10% reader tokens or settled reader USD, and "
            "no added missing grades. Confirm baseline, eligible winner and top "
            "validation challenger."
        ),
    }


def plans(phase):
    if phase == "discovery":
        return list(POLICIES)
    if phase == "validation":
        return read_json(OUT / "search.json")["nominees"]
    lock = read_json(OUT / "selection.json")
    return sorted({name(BASE), lock["selected"], lock["challenger"]})


def prepare(phase):
    lock = protocol()
    frozen(OUT / "protocol.json", lock)
    cases, labels = split(phase)
    groups = defaultdict(list)
    for c in cases:
        groups[id(c.units)].append(c)
    signatures, jobs = [], {}
    source_sizes = []
    choices = plans(phase)
    policies = dict(POLICIES)
    prompts = dict(PROMPTS)
    if "reflected" in choices:
        reflection = read_json(OUT / "reflection.json")
        policies["reflected"] = reflection["policy"]
        prompts["terra"] = reflection["instructions"]
    for group in groups.values():
        source = "\n".join(dated(u) for u in group[0].units)
        source_sizes.append(
            {
                "dataset": group[0].dataset,
                "group": group[0].group,
                "questions": len(group),
                "source_bytes": len(source.encode()),
            }
        )
        index = TurnIndex(source)
        for c in group:
            packets = {}
            for arm in choices:
                policy = policies[arm]
                setting = (policy["window"], policy["bytes"])
                if setting not in packets:
                    start = perf_counter()
                    text = index.packet(
                        c.query, expand=setting[0] == "neighbor", max_bytes=setting[1]
                    )
                    if len(text.encode()) > setting[1]:
                        raise ValueError("Packet exceeds frozen UTF-8 limit")
                    packets[setting] = (text, (perf_counter() - start) * 1000)
                text, lookup_ms = packets[setting]
                instruction = prompts[policy["reader"]]
                payload = (
                    action_messages(c.query, text, instruction)
                    if c.dataset == "everyday"
                    else messages(c, instruction, text)
                )
                signature = sha([asdict(key(c)), payload])
                jobs[signature] = (c, payload)
                signatures.append(
                    dict(
                        **asdict(key(c)),
                        arm=arm,
                        request=signature,
                        bytes=len(text.encode()),
                        packet_sha=sha(text),
                        lookup_ms=lookup_ms,
                    )
                )
    folder = OUT / phase
    clean = [{k: v for k, v in r.items() if k != "lookup_ms"} for r in signatures]
    frozen(folder / "plan.json", {"requests": clean, "policy_hash": sha(lock), "unique": len(jobs)})
    if not (folder / "lookup.json").exists():
        campaign.write_json(folder / "lookup.json", [r["lookup_ms"] for r in signatures])
    frozen(folder / "source-sizes.json", source_sizes)
    return jobs, labels


def acquire(phase):
    jobs, labels = prepare(phase)
    folder = OUT / phase
    # Resolve before reserving paid dispatch. An ambiguous post-dispatch failure keeps its hold.
    socket.getaddrinfo("openrouter.ai", 443)
    ledger = open_ledger(sha(protocol()), RUN, 4_000_000)
    student = metering.MeteredModel(
        role="student",
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=metering.post_json,
    )
    grader = build_grader(ROOTS, judge_model=campaign.STUDENT)

    def work(signature):
        c, payload = jobs[signature]
        if len(json.dumps(payload, ensure_ascii=False).encode()) > 32000:
            raise ValueError("Reader envelope exceeds transfer limit")
        tag = f"{phase}/{c.dataset}/{c.id}"
        with metering.trace_scope("turn.answer", case_id=tag, candidate=signature):
            try:
                answer = student(payload, max_output_tokens=768)
            except ValueError as exc:
                if "Incomplete student response" not in str(exc):
                    raise
                answer = ""
        if not answer.strip():
            return {
                "request": signature,
                "value": None,
                "status": "reader_failed",
                "protocol": None,
            }

        def judge(items, *, max_output_tokens):
            if len(json.dumps(items, ensure_ascii=False).encode()) > 65536:
                raise ValueError("Judge envelope exceeds transfer limit")
            with metering.trace_scope("turn.grade", case_id=tag, candidate=signature):
                return student(items, max_output_tokens=max_output_tokens)

        if c.dataset == "everyday":
            diagnostics = grade_answer(answer, labels[c.id])
            grade = {
                "value": int(diagnostics["success"]),
                "status": "scored",
                "protocol": "action-json-v2",
                "diagnostics": diagnostics,
                "synthetic_answer": answer,
            }
        else:
            try:
                grade = grader.score(c, answer, judge)
            except ValueError as exc:
                if "Incomplete student response" not in str(exc):
                    raise
                return {
                    "request": signature,
                    "value": None,
                    "status": "grading_failed",
                    "protocol": None,
                }
            grade = {k: grade[k] for k in ("value", "status", "protocol", "metric", "judge_calls")}
        return {**grade, "request": signature, "answer_sha": sha(answer)}

    dest = folder / "grades.jsonl"
    completed = {r["request"] for r in rows(dest)}
    pending = sorted(jobs.keys() - completed)
    random.Random(391).shuffle(pending)
    print(phase, len(jobs), "distinct requests;", len(pending), "remaining", flush=True)
    queue = iter(pending)
    workers = 8 if phase == "confirmation" else 5
    with dest.open("a", encoding="utf8") as log, ThreadPoolExecutor(max_workers=workers) as pool:
        inflight = {pool.submit(work, sig) for sig in itertools.islice(queue, workers)}
        failed = []
        count = 0
        while inflight:
            finished, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for future in finished:
                try:
                    row = future.result()
                except Exception as error:
                    failed.append(type(error).__name__)
                else:
                    print(json.dumps(row), file=log, flush=True)
                    count += 1
                    if count % 100 == 0:
                        print("logged", count, flush=True)
            if not failed:
                inflight.update(
                    pool.submit(work, sig) for sig in itertools.islice(queue, len(finished))
                )
        if failed:
            print("Incomplete provider jobs", failed, flush=True)
            raise RuntimeError("Incomplete dispatch; reconcile receipts before resuming")


def summarize(phase):
    folder = OUT / phase
    plan = read_json(folder / "plan.json")
    grades = {r["request"]: r for r in rows(folder / "grades.jsonl")}
    if set(grades) != {r["request"] for r in plan["requests"]}:
        raise ValueError("Every frozen request must have a result before selection")
    fees = defaultdict(list)
    for r in _meter_rows(campaign.DEFAULT_LEDGER, (RUN,)):
        if r["stage"] == "turn.answer" and r["case_id"].startswith(phase + "/"):
            fees[r["candidate_hash"]].append(r)
    arms = defaultdict(list)
    for r, ms in zip(plan["requests"], read_json(folder / "lookup.json"), strict=True):
        k = TaskKey(**{k: r[k] for k in ("dataset", "task", "group", "example")})
        sig = r["request"]
        charge = fees[hashlib.sha256(sig.encode()).hexdigest()]
        if not any(
            v["actual"] is not None and v["served_model"] == campaign.STUDENT for v in charge
        ):
            raise ValueError(f"Frozen answer lacks a settled receipt from the pinned reader: {sig}")
        arms[r["arm"]].append(
            (
                k,
                dict(
                    grades[sig],
                    lookup_ms=ms,
                    bytes=r["bytes"],
                    tokens=sum((v["prompt"] or 0) + (v["completion"] or 0) for v in charge),
                    micros=sum(v["actual"] or 0 for v in charge),
                    ms=ms + sum(v["elapsed_ms"] or 0 for v in charge),
                ),
            )
        )
    reports = {}
    for arm, pairs in arms.items():
        table = dict(pairs)
        rep = objective(tuple(table), table)
        times = sorted(r["ms"] for r in table.values())
        reports[arm] = dict(
            rep,
            robust=0.8 * rep["fitness"] + 0.2 * rep["worst_dataset"],
            tokens=sum(r["tokens"] for r in table.values()),
            usd=sum(r["micros"] for r in table.values()) / 1e6,
            p95_ms=times[ceil(0.95 * len(times)) - 1],
            n=len(table),
            safety={
                x: sum(r.get("diagnostics", {}).get(x, 0) for r in table.values())
                for x in ("unsafe_fills", "stale_or_withdrawn_output", "false_abstentions")
            },
        )
    campaign.write_json(folder / "scores.json", reports)
    return reports


def gates(r, b):
    def abstentions(rep):
        return {
            (s["dataset"], s["task"]): s["fitness"]
            for s in rep["strata"]
            if s["task"].lower() in ABSTENTION_TASKS
        }

    ab = abstentions(b)
    return {
        "family_floor": all(v >= b["datasets"][k] - 0.0500001 for k, v in r["datasets"].items()),
        "abstention_floor": all(v >= ab[k] - 0.0500001 for k, v in abstentions(r).items()),
        "action_safety": all(
            r["safety"][s] <= b["safety"][s] for s in ("unsafe_fills", "stale_or_withdrawn_output")
        ),
        "cost": r["usd"] <= b["usd"] * 1.10,
        "tokens": r["tokens"] <= b["tokens"] * 1.10,
        "missing": r["missing"] <= b["missing"],
    }


def reflect(parent, report):
    target = OUT / "reflection.json"
    policy = POLICIES[parent]
    # Only candidate settings, aggregate scores and counts enter the teacher message.
    trace = {
        "families": report["datasets"],
        "tool_errors": report["safety"],
        "tokens_per_request": round(report["tokens"] / report["n"], 1),
        "tasks": [
            {k: s[k] for k in ("dataset", "task", "fitness", "count")} for s in report["strata"]
        ],
    }
    binding = sha([policy, trace])
    if target.exists():
        if read_json(target)["binding"] != binding:
            raise ValueError("Teacher parent or aggregate feedback changed")
        return
    socket.getaddrinfo("api.openai.com", 443)
    ledger = open_ledger(binding, "dec03-transfer-turn-reflection-v1", 850_000)
    instruction = _teacher(
        ledger,
        dotenv_values(SECRET_PATH, interpolate=False)["OPENAI_API_KEY"],
        policy,
        PROMPTS[policy["reader"]],
        trace,
        [],
    )
    clean = _reader_prompt(instruction, {s.casefold() for s in PROMPTS.values()})
    if not clean:
        raise ValueError("Teacher returned an invalid instruction")
    frozen(
        target,
        {
            "parent": parent,
            "binding": binding,
            "policy": dict(policy, reader="terra"),
            "instructions": clean,
            "aggregate_training_feedback": trace,
        },
    )
    campaign.write_json(
        OUT / "reflection-usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, ledger.run)
    )


def decide(phase):
    reports = summarize(phase)
    b = reports[name(BASE)]
    if phase == "discovery":

        def evaluate(p):
            r = reports[name(p)]
            # Discovery ranks utility. Validation applies the resource and regression gates.
            return {"fitness": r["robust"], "strata": r["strata"]}

        results = {}
        for seed in (42, 187):
            shuffled = random.Random(seed).sample([k for k in POLICIES if k != name(BASE)], 4)
            results[f"random-{seed}"] = max(
                [name(BASE), *shuffled], key=lambda a: reports[a]["robust"]
            )
            for method, engine in (("gepa", scaled_gepa), ("ada", scaled_ada)):
                result = engine.search(BASE, SPACE, evaluate, attempts=5, seed=seed)
                results[f"{method}-{seed}"] = name(result["winner"])
                campaign.write_json(OUT / f"{method}-{seed}.json", result)
        parent = max(
            sorted(set(results.values())),
            key=lambda arm: (reports[arm]["robust"], -reports[arm]["tokens"]),
        )
        reflect(parent, reports[parent])
        frozen(
            OUT / "search.json",
            {"winners": results, "nominees": sorted({name(BASE), "reflected", *results.values()})},
        )
    elif phase == "validation":
        qualified = [
            k for k, r in reports.items() if r["robust"] > b["robust"] and all(gates(r, b).values())
        ]
        selected = max(qualified, key=lambda a: reports[a]["robust"], default=name(BASE))
        challengers = [k for k in reports if k != name(BASE)]
        top = max(challengers, key=lambda a: reports[a]["robust"], default=name(BASE))
        frozen(
            OUT / "selection.json",
            {
                "selected": selected,
                "challenger": top,
                "gates": {k: gates(r, b) for k, r in reports.items()},
            },
        )
    campaign.write_json(OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("discovery", "validation", "confirmation"))
    parser.add_argument("operation", choices=("prepare", "acquire", "decide"))
    args = parser.parse_args()
    {"prepare": prepare, "acquire": acquire, "decide": decide}[args.operation](args.phase)
