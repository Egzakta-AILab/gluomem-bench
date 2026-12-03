"""Run frozen second-lookup candidates and fixed-budget controls on matched questions."""

import argparse
import hashlib
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

from . import campaign, metering
from .multitask_data import load_multitask_data
from .multitask_grading import build_grader
from .multitask_live import SEED, LiveEvaluation, dated_units, digest, key, select_panel
from .multitask_search import retrieve
from .second_lookup import second_packet


def fixed(case, program, *, limit):
    return retrieve(case.query, dated_units(case), program, budget_bytes=limit)


ARMS = {
    "two": partial(fixed, limit=2048),
    "three": partial(fixed, limit=3072),
    "four": partial(fixed, limit=4096),
    "lookup": second_packet,
}


def get_panel(mode, roots, prior):
    if mode == "fresh":
        from .fresh_lookup_panel import fresh_panel_with_audit

        return fresh_panel_with_audit(roots, prior)
    data = load_multitask_data(roots, per_task=24, beam_histories=20, prefer_support=False)
    panel = select_panel(data.samples, "dev", 16)
    if data.inventory != prior["dataset_hashes"] or [asdict(key(c)) for c in panel] != prior["dev"]:
        raise ValueError("Prior approved sample changed")
    return panel, {"source": prior["run"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--panel", choices=["dev", "fresh"], required=True)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    prior = json.loads((args.prior / "manifest.json").read_text(encoding="utf-8"))
    cases, audit = get_panel(args.panel, args.data_dir, prior)
    if len(cases) != (48 if args.panel == "fresh" else 64):
        raise ValueError("Unexpected panel size")
    run = f"dec03-second-lookup-{args.panel}-v1"
    manifest = {
        "run": run,
        "panel": [asdict(key(c)) for c in cases],
        "arms": list(ARMS),
        "model": campaign.STUDENT,
        "output_limit": 768,
        "cap_micros": 1_750_000,
        "rule": (
            "Advance on fresh balanced score at least as high as every fixed control, "
            "no family more than five points below four, at least 10% fewer reader tokens "
            "and a smaller reader bill than four."
        ),
        "code": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("second_lookup.py", "second_lookup_live.py", "multitask_live.py")
        },
    }
    args.out.mkdir(exist_ok=False, parents=True)
    campaign.write_json(args.out / "manifest.json", manifest)
    campaign.write_json(args.out / "audit.json", audit)
    if not args.live:
        return
    grader = build_grader(args.data_dir, judge_model=campaign.STUDENT)
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER,
        run,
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
    lock = threading.Lock()
    evaluators = {
        n: LiveEvaluation(model, grader, args.out, packet_factory=f, arm=n) for n, f in ARMS.items()
    }
    for evaluator in evaluators.values():
        evaluator.lock = lock
    jobs = [(n, c) for c in cases for n in ARMS]
    random.Random(8501).shuffle(jobs)

    def run_job(job):
        n, c = job
        evaluators[n].score(SEED, (c,))

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run_job, jobs))
        campaign.write_json(
            args.out / "result.json", {n: e.score(SEED, cases) for n, e in evaluators.items()}
        )
    finally:
        campaign.write_json(
            args.out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, run)
        )


if __name__ == "__main__":
    main()
