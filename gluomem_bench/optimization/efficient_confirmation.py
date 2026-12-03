"""Repeat the two fixed-budget arms on the exact authorized development roster."""

import argparse
import json
import math
import os
import random
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from threading import Lock

from . import campaign, metering
from .efficient_reader import ARMS
from .multitask_contrast import paired_report
from .multitask_data import load_multitask_data
from .multitask_grading import build_grader
from .multitask_live import LiveEvaluation, digest, key, select_panel
from .multitask_objective import TaskKey, objective

RUN = "dec03-budget2k-confirm-v1"
NAMES = ("seed4k", "budget2k")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, action="append", required=True)
    p.add_argument("--live", action="store_true")
    p.add_argument("--resume-first", type=Path, help="Use a fully settled first block")
    args = p.parse_args()
    prior = json.loads((args.prior / "manifest.json").read_text(encoding="utf-8"))
    data = load_multitask_data(args.data_dir, per_task=24, beam_histories=20, prefer_support=False)
    dev = select_panel(data.samples, "dev", 16)
    roster = tuple(map(key, dev))
    if data.inventory != prior["dataset_hashes"] or [asdict(k) for k in roster] != prior["dev"]:
        raise ValueError("Frozen panel mismatch")
    manifest = {
        "run": RUN,
        "roster": prior["dev"],
        "arms": {n: asdict(ARMS[n]) for n in NAMES},
        "replicates": 2,
        "cap_micros": 3_000_000,
        "student": campaign.STUDENT,
        "decision": (
            "Claim a repeated quality gain only if the 2 KB arm leads in both fresh blocks. "
            "Report each dataset and the five-point floor separately. "
            "The same 64 questions form all blocks."
        ),
    }
    results = []
    start = 0
    if args.resume_first:
        original = json.loads((args.resume_first / "manifest.json").read_text(encoding="utf-8"))
        if original != manifest:
            raise ValueError("Interrupted run settings do not match the frozen confirmation")
        with closing(
            sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            used, pending, other_stages = db.execute(
                """SELECT SUM(actual),SUM(actual IS NULL),SUM(stage NOT LIKE 'joint.%.r1_%')
                FROM calls JOIN optimization_usage USING(id) WHERE run=?""",
                (RUN,),
            ).fetchone()
        if used is None or pending or other_stages:
            raise ValueError("First-block ledger is incomplete or contains a later block")
        results.append(summarize(args.resume_first, roster, RUN, 0))
        manifest["cap_micros"] -= used
        manifest["run"] += "-second"
        start = 1
    run_name = manifest["run"]
    args.out.mkdir(exist_ok=False, parents=True)
    campaign.write_json(args.out / "manifest.json", manifest)
    if not args.live:
        return
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER,
        run_name,
        manifest["cap_micros"],
        digest(json.dumps(manifest, sort_keys=True)),
    )
    model = metering.MeteredModel(
        role="student",
        key=os.environ["OPENROUTER_API_KEY"],
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        client=metering.post_json,
        ledger=ledger,
    )
    grader = build_grader(args.data_dir, judge_model=campaign.STUDENT)
    try:
        for block in range(start, 2):
            lock = Lock()
            evaluators = {}
            for name in NAMES:
                evaluators[name] = LiveEvaluation(
                    model,
                    grader,
                    args.out,
                    packet_factory=ARMS[name].evidence,
                    arm=f"r{block + 1}_{name}",
                )
                evaluators[name].lock = lock
            jobs = [(n, s) for n in NAMES for s in dev]
            random.Random(580 + block).shuffle(jobs)

            def run(job, current=evaluators):
                n, s = job
                current[n].score(ARMS[n].candidate, (s,))

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(run, jobs))
            results.append(summarize(args.out, roster, run_name, block))
            campaign.write_json(args.out / "result.json", results)
    finally:
        campaign.write_json(
            args.out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, run_name)
        )


def summarize(directory, roster, run_name, block):
    all_rows = [
        json.loads(s) for s in (directory / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    outcomes, resources, grades = {}, {}, []
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        for name in NAMES:
            arm = f"r{block + 1}_{name}"
            selected = [r for r in all_rows if r["arm"] == arm]
            rows = {TaskKey(**{f: r[f] for f in TaskKey.__dataclass_fields__}): r for r in selected}
            if set(rows) != set(roster) or len(selected) != len(roster):
                raise ValueError("Incomplete or duplicate confirmation rows")
            grades.append(rows)
            outcomes[name] = objective(roster, rows)
            count, tin, tout, usd, pending = db.execute(
                """SELECT COUNT(*),SUM(prompt),SUM(completion),SUM(actual),SUM(actual IS NULL)
                FROM calls JOIN optimization_usage USING(id) WHERE run=? AND stage=?""",
                (run_name, "joint.answer." + arm),
            ).fetchone()
            if count != len(roster) or pending:
                raise ValueError("Reader receipts missing or incomplete")
            times = sorted(r["ask_ms"] for r in selected)
            resources[name] = dict(
                input=tin,
                output=tout,
                usd=usd / 1e6,
                p95_ms=times[math.ceil(0.95 * len(times)) - 1],
            )
    return dict(outcomes=outcomes, paired=paired_report(roster, *grades), reader=resources)


if __name__ == "__main__":
    main()
