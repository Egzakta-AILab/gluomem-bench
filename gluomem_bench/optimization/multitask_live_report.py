"""Replay the joint prompt/program experiment from redacted trials and metering receipts."""

import argparse
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from .multitask_contrast import paired_report
from .multitask_objective import TaskKey, objective


def signature(candidate):
    return hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()


def replay(directory, ledger):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    manifest = read("manifest.json")
    frozen = read("frozen.json")
    reported = read("result.json") if (directory / "result.json").is_file() else None
    manual, seed = frozen["manual"], frozen["seed"]
    frozen["manual_prompt_only"] = {**seed, "instructions": manual["instructions"]}
    frozen["manual_program_only"] = {**seed, "program": manual["program"]}
    roster = tuple(TaskKey(**row) for row in manifest["dev"])
    rows = defaultdict(dict)
    for line in (directory / "trials.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["split"] != "dev":
            continue
        key = TaskKey(*(row[field] for field in ("dataset", "task", "group", "example")))
        grades = rows[row["candidate"]]
        if key in grades:
            raise ValueError("Repeated development trial")
        grades[key] = row
    resources = defaultdict(dict)
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for sig, stage, requests, tin, tout, usd, pending in db.execute(
            """SELECT candidate_hash, stage, COUNT(*), SUM(prompt), SUM(completion),
                      SUM(actual), SUM(actual IS NULL)
               FROM optimization_usage JOIN calls USING(id)
               WHERE run=? AND case_id LIKE 'dev/%' GROUP BY candidate_hash,stage""",
            (manifest["run"],),
        ):
            resources[sig][stage] = dict(
                requests=requests,
                input_tokens=tin,
                output_tokens=tout,
                usd=usd / 1e6,
                pending=pending,
            )
    arms, comparisons = {}, {}
    for name, candidate in frozen.items():
        sig = signature(candidate)
        grades = rows[sig]
        scores = objective(roster, grades)
        if set(grades) != set(roster) or (reported is not None and scores != reported[name]):
            raise ValueError(f"Development receipts disagree with frozen panel for {name}")
        latency = sorted(row["ask_ms"] for row in grades.values())
        timing = {f"p{p}_ms": latency[math.ceil(len(latency) * p / 100) - 1] for p in (50, 95)}
        arms[name] = dict(signature=sig, **scores, serving_latency=timing, ledger=resources[sig])
        if name != "seed":
            comparisons[name] = paired_report(roster, rows[signature(seed)], grades)
    training = {}
    for method in ("gepa", "adaevolve"):
        receipt = read(f"{method}-train.json")
        training[method] = [
            dict(
                candidate=signature(r["candidate"]),
                program=r["candidate"]["program"],
                fitness=r["fitness"],
            )
            for r in receipt["training_candidates"]
        ]
    return {
        "run": manifest["run"],
        "train_n": len(manifest["train"]),
        "dev_n": len(roster),
        "arms": arms,
        "paired_against_seed": comparisons,
        "training": training,
        "usage_at_run_finish": read("usage.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "ledger", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--restore-result",
        action="store_true",
        help="Restore a missing aggregate from complete per-question receipts.",
    )
    args = parser.parse_args()
    report = replay(args.directory, args.ledger)
    if args.restore_result and not (args.directory / "result.json").exists():
        from .campaign import write_json

        scores = {
            name: {
                k: v for k, v in arm.items() if k not in {"signature", "serving_latency", "ledger"}
            }
            for name, arm in report["arms"].items()
        }
        write_json(args.directory / "result.json", scores)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
