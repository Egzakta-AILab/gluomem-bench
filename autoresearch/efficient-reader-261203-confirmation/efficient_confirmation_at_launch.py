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

RUN = "dec03-budget2k-confirm-v1"
NAMES = ("seed4k", "budget2k")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, action="append", required=True)
    p.add_argument("--live", action="store_true")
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
        "decision": "Claim a repeated quality gain only if the 2 KB arm leads in both fresh blocks. Report each dataset and the five-point floor separately. The same 64 questions form all blocks.",
    }
    args.out.mkdir(exist_ok=False, parents=True)
    campaign.write_json(args.out / "manifest.json", manifest)
    if not args.live:
        return
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER,
        RUN,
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
    results = []
    try:
        for block in range(2):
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

            def run(job):
                n, s = job
                evaluators[n].score(ARMS[n].candidate, (s,))

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(run, jobs))
            outcomes = {n: evaluators[n].score(ARMS[n].candidate, dev) for n in NAMES}
            rows = [{k: v for (_, k), v in evaluators[n].cache.items()} for n in NAMES]
            pair = paired_report(roster, *rows)
            resources = {}
            with closing(
                sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
            ) as db:
                for name, arm_rows in zip(NAMES, rows, strict=True):
                    usage = db.execute(
                        """SELECT count(*),SUM(prompt),SUM(completion),SUM(actual),SUM(actual IS NULL)
                        FROM calls JOIN optimization_usage USING(id) WHERE run=? AND stage=?""",
                        (RUN, f"joint.answer.r{block + 1}_{name}"),
                    ).fetchone()
                    if usage[0] != len(roster) or usage[4]:
                        raise ValueError("Reader receipts missing or incomplete")
                    times = sorted(r["ask_ms"] for r in arm_rows.values())
                    resources[name] = dict(
                        input=usage[1],
                        output=usage[2],
                        usd=usage[3] / 1e6,
                        p95_ms=times[math.ceil(0.95 * len(times)) - 1],
                    )
            results.append(dict(outcomes=outcomes, paired=pair, reader=resources))
            campaign.write_json(args.out / "result.json", results)
    finally:
        campaign.write_json(
            args.out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )


if __name__ == "__main__":
    main()
