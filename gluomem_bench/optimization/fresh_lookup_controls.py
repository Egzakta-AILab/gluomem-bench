"""Measure a reader with empty memory and complete annotated sources on the fresh lookup panel."""

import argparse
import json
import os
import random
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from threading import Lock

from . import campaign, metering
from .fresh_lookup_panel import fresh_panel
from .multitask_controls import has_annotated_support, no_memory, support_only
from .multitask_grading import build_grader
from .multitask_live import SEED, LiveEvaluation, digest, key
from .multitask_objective import TaskKey, objective

RUN = "dec03-fresh-lookup-controls-v1"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "fixed", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--data-dir", type=Path, action="append", required=True)
    args = p.parse_args()
    fixed = json.loads((args.fixed / "manifest.json").read_text(encoding="utf-8"))
    cases = fresh_panel(args.data_dir, args.prior / "manifest.json")
    if fixed["panel"] != [asdict(key(c)) for c in cases] or len(cases) != 48:
        raise ValueError("Different fresh roster")
    oracle = tuple(
        c
        for c in cases
        if has_annotated_support(c) and set(c.support_ids) <= set(support_only(c, SEED.program).ids)
    )
    cap = 1_000_000
    # Reserve the separate active-reader ceiling even if that run has not finished.
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        actual, pending, nread = db.execute(
            """SELECT SUM(actual), SUM(actual IS NULL),SUM(stage LIKE 'joint.answer.%')
               FROM calls JOIN optimization_usage USING(id) WHERE run=?""",
            (fixed["run"],),
        ).fetchone()
    if not (args.fixed / "result.json").is_file() or pending or nread != 4 * 48:
        raise ValueError("Fixed-arm fresh run has not settled")
    if actual + 1_250_000 + cap > 3_000_000:
        raise ValueError("Insufficient uncommitted fresh-panel budget")
    samples = {"empty": cases, "annotated": oracle}
    manifest = {
        "run": RUN,
        "model": campaign.STUDENT,
        "cap_micros": cap,
        "fixed_settled_micros": actual,
        "arms": {n: [asdict(key(c)) for c in rows] for n, rows in samples.items()},
        "method": (
            "The privileged-evidence arm includes only answerable questions where every "
            "annotated unit fits in 4096 bytes. No score determines inclusion."
        ),
    }
    args.out.mkdir(exist_ok=False, parents=True)
    campaign.write_json(args.out / "manifest.json", manifest)
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER, RUN, cap, digest(json.dumps(manifest, sort_keys=True))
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
    evaluators = {
        n: LiveEvaluation(model, grader, args.out, packet_factory=f, arm=n)
        for n, f in (("empty", no_memory), ("annotated", support_only))
    }
    lock = Lock()
    for e in evaluators.values():
        e.lock = lock
    jobs = [(n, c) for n, rows in samples.items() for c in rows]
    random.Random(1928).shuffle(jobs)

    def run(job):
        n, c = job
        evaluators[n].score(SEED, (c,))

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, jobs))
        all_rows = {}
        for path in (args.out / "trials.jsonl", args.fixed / "trials.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                k = TaskKey(**{field: r[field] for field in TaskKey.__dataclass_fields__})
                bykey = all_rows.setdefault(r["arm"], {})
                if k in bykey:
                    raise ValueError("Duplicate reader outcome")
                bykey[k] = r
        result = {}
        for subset, rows in samples.items():
            keys = tuple(map(key, rows))
            result[subset] = {
                n: objective(keys, {k: v[k] for k in keys})
                for n, v in all_rows.items()
                if set(keys) <= v.keys()
            }
        campaign.write_json(args.out / "result.json", result)
    finally:
        campaign.write_json(
            args.out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )


if __name__ == "__main__":
    main()
