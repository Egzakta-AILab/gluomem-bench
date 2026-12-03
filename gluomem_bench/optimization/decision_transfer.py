"""Measure portable decision instructions on a fixed subset of authorized public queries."""

import argparse
import random
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from threading import Lock

from dotenv import dotenv_values

from . import campaign, metering
from .chrono_reader import SECRET_PATH, open_ledger, read_json, rows, sha
from .chrono_report import percentile, usage
from .multitask_grading import build_grader
from .multitask_live import SEED, SOURCES, LiveEvaluation, digest, key
from .multitask_objective import TaskKey, objective
from .scaled_campaign_report import _leave_one_group_out, _objective_bounds
from .scaled_outcomes import _Candidate
from .scaled_panels import build_panels
from .scaled_rank import BASE, packet

BENCH = Path(__file__).resolve().parents[2]
OLD = BENCH / "autoresearch/scaled-search-261203"
OUT = BENCH / "autoresearch/decision-transfer-261203"
MANUAL = (
    "Read the request first. For each requested item, use the request’s explicit choices and "
    "the evidence that applies to the named entity, occasion, and time. Apply a later change "
    "only to the part it changes. Keep independently supported details. Distinguish decisions "
    "and observations from suggestions and examples. If the applicable evidence is missing or "
    "the ambiguity cannot be resolved, use the requested unknown response. Follow the requested "
    "output format."
)


def identity(r):
    return TaskKey(*(r[k] for k in ("dataset", "task", "group", "example")))


def choose(cases):
    result = []
    for family in SOURCES:
        groups = defaultdict(lambda: defaultdict(list))
        for case in cases:
            if case.dataset == family:
                groups[case.task][case.group].append(case)
        queues = []
        for task in sorted(groups, key=digest):
            buckets = [
                sorted(items, key=lambda c: digest("decision-v1/" + c.id))
                for _, items in sorted(groups[task].items(), key=lambda item: digest(item[0]))
            ]
            queues.append(
                [b[i] for i in range(max(map(len, buckets))) for b in buckets if i < len(b)]
            )
        order = [q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)]
        result.extend(order[:32])
    if len(result) != 128 or len({key(c) for c in result}) != 128:
        raise ValueError("Invalid public roster")
    return result


def run(roots, phase, nominee):
    cases = build_panels(roots, BENCH)[3]
    if [asdict(key(c)) for c in cases] != read_json(OLD / "panels.json")["confirmation"]:
        raise ValueError("Public corpus no longer matches the approved roster")
    chosen = choose(cases)
    old = {
        identity(r): r
        for r in rows(OLD / "live/trials.jsonl")
        if r["arm"] == "outcome.confirmation.00"
    }
    packets = {key(c): packet(c, BASE) for c in chosen}
    for k, p in packets.items():
        if len(p.text.encode()) > 4096 or digest(p.text) != old[k]["packet_sha256"]:
            raise ValueError("Transfer would change previously approved evidence")
    arms = {"short": SEED.instructions, "manual": MANUAL}
    if phase == "nominee":
        if not nominee or not nominee.strip() or len(nominee) > 1600:
            raise ValueError("Expected a frozen portable reader")
        if nominee in arms.values():
            campaign.write_json(
                OUT / "nominee-reuse.json",
                {"arm": next(k for k, v in arms.items() if v == nominee)},
            )
            return
        arms = {"nominee": nominee}
    name = f"dec03-decision-public-{phase}"
    folder = OUT / phase
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": campaign.STUDENT,
        "arms": arms,
        "cases": [asdict(key(c)) for c in chosen],
        "packets": [digest(packets[key(c)].text) for c in chosen],
        "budget_usd": 1.5,
    }
    path = folder / "freeze.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Public run freeze has changed")
    campaign.write_json(path, manifest)
    ledger = open_ledger(sha(manifest), name, 1_500_000)
    model = metering.MeteredModel(
        role="student",
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"].strip(),
        ledger=ledger,
        client=metering.post_json,
    )
    grader = build_grader(roots, judge_model=campaign.STUDENT)
    lock = Lock()
    evaluators = {}
    for arm, instruction in arms.items():
        cand = _Candidate(instruction, BASE)
        ev = LiveEvaluation(
            model,
            grader,
            folder,
            packet_factory=lambda c, _: packets[key(c)],
            arm=arm,
            record_failures=True,
        )
        ev.lock = lock
        evaluators[arm] = (cand, ev)
    seen = {(r["arm"], identity(r)) for r in rows(folder / "trials.jsonl")}
    rng = random.Random(1203)
    rng.shuffle(chosen)
    jobs = []
    for c in chosen:
        order = list(arms)
        rng.shuffle(order)
        jobs.extend((a, c) for a in order if (a, key(c)) not in seen)

    def dispatch(job):
        a, c = job
        cand, ev = evaluators[a]
        return ev.score_one(cand, c, digest(cand.encode()))[1]

    with ThreadPoolExecutor(max_workers=3) as pool:
        for index in range(0, len(jobs), 6):
            batch = list(pool.map(dispatch, jobs[index : index + 6]))
            if len(batch) >= 3 and all(r["status"] == "reader_failed" for r in batch):
                raise RuntimeError("Repeated reader failures; inspect metered calls")
    campaign.write_json(
        folder / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, name)
    )
    report()


def report():
    base = rows(OUT / "manual/trials.jsonl")
    extra = rows(OUT / "nominee/trials.jsonl")
    ro = tuple(TaskKey(**r) for r in read_json(OUT / "manual/freeze.json")["cases"])
    by_arm = defaultdict(dict)
    for r in base + extra:
        k = identity(r)
        if k not in ro or k in by_arm[r["arm"]]:
            raise ValueError("Unexpected public receipt")
        by_arm[r["arm"]][k] = r
    if any(len(by_arm[arm]) != len(ro) for arm in ("short", "manual")):
        return
    by_arm = {a: v for a, v in by_arm.items() if len(v) == len(ro)}
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        calls = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM calls JOIN optimization_usage USING(id) "
                "WHERE run LIKE 'dec03-decision-public-%'"
            )
        ]
    out = {}
    for a, receipts in by_arm.items():
        if len(receipts) != len(ro):
            raise ValueError(f"Incomplete {a} public reader")
        control = by_arm["short"]
        complete = [
            k for k in ro if receipts[k]["value"] is not None and control[k]["value"] is not None
        ]
        delta = [receipts[k]["value"] - control[k]["value"] for k in complete]
        measured = [r for r in calls if r["stage"] == f"joint.answer.{a}"]
        out[a] = {
            "native": objective(ro, receipts),
            "complete_pairs": len(complete),
            "paired_native_delta": objective(tuple(complete), {k: receipts[k] for k in complete})[
                "fitness"
            ]
            - objective(tuple(complete), {k: control[k] for k in complete})["fitness"],
            "improved": sum(x > 0 for x in delta),
            "lost": sum(x < 0 for x in delta),
            "answer_usage": usage(measured),
            "missing_grade_bounds": _objective_bounds(ro, control, receipts),
            "history_sensitivity": _leave_one_group_out(ro, control, receipts),
            "answer_p95_ms": percentile(
                [r["elapsed_ms"] for r in measured if r["elapsed_ms"] is not None], 0.95
            ),
        }
    historical = {
        identity(r): r
        for r in rows(OLD / "live/trials.jsonl")
        if r["arm"] == "outcome.confirmation.00" and identity(r) in ro
    }
    current = by_arm["short"]
    if any(historical[k]["packet_sha256"] != current[k]["packet_sha256"] for k in ro):
        raise ValueError("Baseline repeat received different evidence")
    repeated = {
        "identical_answers": sum(
            current[k]["answer_sha256"] == historical[k]["answer_sha256"] for k in ro
        ),
        "previous_native": objective(ro, historical),
        "current_native": out["short"]["native"],
        "groups_by_family": {
            name: len({k.group for k in ro if k.dataset == name}) for name in SOURCES
        },
    }
    campaign.write_json(
        OUT / "results.json", {"arms": out, "baseline_repeat": repeated, "all_calls": usage(calls)}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("manual", "nominee"))
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    args = parser.parse_args()
    run(
        args.data_dir,
        args.phase,
        args.prompt_file.read_text(encoding="utf8").strip() if args.prompt_file else None,
    )
