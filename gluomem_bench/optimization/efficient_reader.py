"""Train-select cost-efficient memory readers on a previously authorized frozen panel."""

import argparse
import hashlib
import json
import os
import random
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

from . import campaign, metering
from .compact_evidence import compact_packet
from .multitask_data import load_multitask_data
from .multitask_grading import build_grader
from .multitask_live import MANUAL, SEED, LiveEvaluation, dated_units, digest, key, select_panel
from .multitask_optimizers import JointCandidate
from .multitask_search import retrieve

RUN = "dec03-efficient-reader-v1"
CAP_MICROS = 3_000_000
CONCISE = (
    "Give the shortest complete answer supported by the records. Follow the requested format. "
    "Track who said what, dates and corrections. Include every requested item. "
    "When information is missing, say so briefly. Omit preambles and unsolicited explanations."
)


@dataclass(frozen=True)
class Arm:
    candidate: JointCandidate
    byte_cap: int
    excerpt: bool = False

    def evidence(self, case, program):
        if self.excerpt:
            return compact_packet(case, program, budget_bytes=self.byte_cap)
        return retrieve(case.query, dated_units(case), program, budget_bytes=self.byte_cap)


def concise(cap, excerpt=False):
    return Arm(JointCandidate(CONCISE, SEED.program), cap, excerpt)


ARMS = {
    "seed4k": Arm(SEED, 4096),
    "manual4k": Arm(MANUAL, 4096),
    "budget2k": Arm(SEED, 2048),
    "concise2k": concise(2048),
    "compact2k": concise(2048, True),
    "compact3k": concise(3072, True),
    "concise4k": concise(4096),
}
TRAIN = tuple(name for name in ARMS if name != "manual4k")


def select_finalists(quality, spend):
    """Pick the best quality within the efficiency targets, plus the cheapest other arm."""
    base = spend["seed4k"]
    challengers = [n for n in TRAIN if n != "seed4k"]
    eligible = [
        n
        for n in challengers
        if spend[n]["tokens"] <= 0.9 * base["tokens"] and spend[n]["micros"] < base["micros"]
    ]

    def best(names):
        return max(names, key=lambda n: (quality[n]["fitness"], -spend[n]["tokens"]))

    winner = best(eligible or challengers)
    others = [n for n in challengers if n != winner]
    # Prioritize a second candidate within two training points of the first.
    competitive = [n for n in others if quality[n]["fitness"] >= quality[winner]["fitness"] - 0.02]
    second = min(competitive or others, key=lambda n: (spend[n]["micros"], -quality[n]["fitness"]))
    return {
        "eligible": eligible,
        "selected": [winner, second],
        "arms": list(dict.fromkeys(["seed4k", "manual4k", "budget2k", winner, second])),
    }


def reader_spend(split):
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        rows = db.execute(
            """SELECT stage, COUNT(*), SUM(prompt + completion), SUM(actual), SUM(actual IS NULL)
               FROM optimization_usage JOIN calls USING(id)
               WHERE run=? AND case_id LIKE ? AND stage LIKE 'joint.answer.%' GROUP BY stage""",
            (RUN, split + "/%"),
        ).fetchall()
    if any(pending or total is None for _, _, _, total, pending in rows):
        raise ValueError("Unsettled answer charges")
    return {
        stage.split(".")[-1]: {"requests": requests, "tokens": tokens, "micros": usd}
        for stage, requests, tokens, usd, _ in rows
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, action="append", required=True)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    prior = json.loads((args.prior / "manifest.json").read_text(encoding="utf-8"))
    data = load_multitask_data(args.data_dir, per_task=24, beam_histories=20, prefer_support=False)
    panels = {
        split: select_panel(data.samples, split, size)
        for split, size in [("train", 12), ("dev", 16)]
    }
    if data.inventory != prior["dataset_hashes"] or any(
        [asdict(key(s)) for s in panel] != prior[split] for split, panel in panels.items()
    ):
        raise ValueError("Prior authorized sample or source hashes differ")
    package = Path(__file__).parent
    manifest = {
        "run": RUN,
        "student": campaign.STUDENT,
        "prior_manifest": digest(json.dumps(prior, sort_keys=True)),
        "train": prior["train"],
        "dev": prior["dev"],
        "arms": {"train": TRAIN},
        "options": {n: asdict(a) for n, a in ARMS.items()},
        "max_output_tokens": 768,
        "code_sha256": {
            n: hashlib.sha256((package / n).read_bytes()).hexdigest()
            for n in ("compact_evidence.py", "efficient_reader.py", "multitask_live.py")
        },
        "selection": (
            "Best training quality with >=10% fewer answer tokens and lower reader cost than "
            "fresh seed; if none qualify use best quality. Second pick cheapest within two "
            "quality points of first among others, or cheapest other."
        ),
        "promotion": (
            "On development: quality >= both controls, no dataset more than 5 points below "
            "seed, >=10% fewer total reader tokens and lower reader cost than seed. Public "
            "development pass qualifies only for product confirmation."
        ),
        "cap_microdollars": CAP_MICROS,
    }
    args.out.mkdir(exist_ok=False, parents=True)
    campaign.write_json(args.out / "manifest.json", manifest)
    if not args.live:
        return
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER, RUN, CAP_MICROS, digest(json.dumps(manifest, sort_keys=True))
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
    lock = threading.Lock()
    evaluators = {
        n: LiveEvaluation(model, grader, args.out, packet_factory=a.evidence, arm=n)
        for n, a in ARMS.items()
    }
    for evaluator in evaluators.values():
        evaluator.lock = lock

    def evaluate(split, names):
        jobs = [(name, case) for case in panels[split] for name in names]
        random.Random(219).shuffle(jobs)

        def run(job):
            name, case = job
            evaluators[name].score(ARMS[name].candidate, (case,))

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(run, jobs))
        return {n: evaluators[n].score(ARMS[n].candidate, panels[split]) for n in names}

    try:
        quality = evaluate("train", TRAIN)
        spend = reader_spend("train")
        if any(spend[n]["requests"] != len(panels["train"]) for n in TRAIN):
            raise ValueError("Incomplete or duplicated train reader receipts")
        campaign.write_json(args.out / "train.json", quality)
        frozen = select_finalists(quality, spend)
        campaign.write_json(args.out / "frozen.json", {**frozen, "train_reader_usage": spend})
        campaign.write_json(args.out / "result.json", evaluate("dev", frozen["arms"]))
    finally:
        campaign.write_json(
            args.out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )


if __name__ == "__main__":
    main()
