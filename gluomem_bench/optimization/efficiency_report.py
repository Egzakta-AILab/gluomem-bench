"""Replay reader efficiency trials against same-panel controls and historical receipts."""

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from .campaign import write_json
from .metering import SHARED_LIMIT
from .multitask_contrast import paired_report
from .multitask_live_report import signature
from .multitask_objective import TaskKey, objective

MICROS_PER_USD = 1_000_000


def _json(directory, filename):
    return json.loads((directory / filename).read_text(encoding="utf-8"))


def _key(row):
    return TaskKey(row["dataset"], row["task"], row["group"], row["example"])


def _load_trials(directory, *, historical=False):
    groups = defaultdict(dict)
    with (directory / "trials.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if historical and row["split"] != "dev":
                continue
            arm = row["candidate"] if historical else row["arm"]
            grades = groups[row["split"], arm]
            key = _key(row)
            if key in grades:
                raise ValueError(f"Repeated trial for {row['split']}/{arm}/{key.example}")
            grades[key] = row
    return groups


def _percentiles(values):
    samples = sorted(value for value in values if value is not None)
    return {
        f"p{p}_ms": samples[math.ceil(len(samples) * p / 100) - 1] if samples else None
        for p in (50, 95)
    }


def _usage(rows):
    return {
        "requests": len(rows),
        "settled_requests": sum(row["actual"] is not None for row in rows),
        "input_tokens": sum(row["prompt"] or 0 for row in rows),
        "output_tokens": sum(row["completion"] or 0 for row in rows),
        "provider_receipt_usd": sum(
            row["actual"] or 0 for row in rows if row["accounting"] == "provider_receipt"
        )
        / MICROS_PER_USD,
        "settled_accounted_usd": sum(row["actual"] or 0 for row in rows) / MICROS_PER_USD,
        "pending_holds_usd": sum(row["held"] for row in rows if row["actual"] is None)
        / MICROS_PER_USD,
        "latency": _percentiles(row["elapsed_ms"] for row in rows),
    }


def _resources(rows):
    stages = defaultdict(list)
    for row in rows:
        stages[row["stage"]].append(row)
    return {
        "total": _usage(rows),
        "by_stage": {stage: _usage(items) for stage, items in sorted(stages.items())},
    }


def _ledger(ledger, run, prior_run):
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        receipts = db.execute(
            """SELECT run, stage, case_id, candidate_hash, elapsed_ms, accounting,
                      actual, held, prompt, completion
               FROM optimization_usage JOIN calls USING(id)
               WHERE run IN (?, ?)""",
            (run, prior_run),
        ).fetchall()
        settled, holds = db.execute(
            """SELECT COALESCE(SUM(actual), 0),
                      COALESCE(SUM(CASE WHEN actual IS NULL THEN held ELSE 0 END), 0)
               FROM calls"""
        ).fetchone()
        caps = dict(
            db.execute(
                "SELECT run, cap FROM optimization_runs WHERE run IN (?, ?)", (run, prior_run)
            ).fetchall()
        )
    global_budget = {
        "shared_cap_usd": SHARED_LIMIT / MICROS_PER_USD,
        "prior_allowance_outside_ledger_usd": 2,
        "global_settled_accounted_usd": settled / MICROS_PER_USD,
        "global_pending_holds_usd": holds / MICROS_PER_USD,
        "global_available_usd": (SHARED_LIMIT - settled - holds) / MICROS_PER_USD,
    }
    current, historical = [], []
    for row in receipts:
        (current if row["run"] == run else historical).append(row)
    run_usage = _usage(current)
    if run in caps:
        run_usage["cap_usd"] = caps[run] / MICROS_PER_USD
        run_usage["available_usd"] = (
            caps[run]
            - sum(row["held"] if row["actual"] is None else row["actual"] for row in current)
        ) / MICROS_PER_USD
    return current, historical, {**global_budget, "run": run_usage}


def _arm_report(roster, grades, ledger_rows):
    hashes = {row["candidate"] for row in grades.values()}
    hashes.update(row["candidate_hash"] for row in ledger_rows if row["candidate_hash"])
    if len(hashes) > 1:
        raise ValueError("An arm used more than one candidate")
    return {
        "candidate_sha256": next(iter(hashes), None),
        "trial_receipts": len(grades),
        "quality": objective(roster, grades),
        "serving_latency": _percentiles(row.get("ask_ms") for row in grades.values()),
        "ledger": _resources(ledger_rows),
    }


def _comparison(roster, baseline, candidate):
    report = paired_report(roster, baseline, candidate)
    cases = defaultdict(list)
    for key in roster:
        old = baseline.get(key, {}).get("value")
        new = candidate.get(key, {}).get("value")
        if old is None or new is None:
            category = (
                "neither"
                if old is None and new is None
                else ("baseline_only" if new is None else "candidate_only")
            )
        elif new == old:
            continue
        else:
            category = "wins" if new > old else "losses"
        cases[category].append({**asdict(key), "baseline": old, "candidate": new})
    fields = ("wins", "losses", "ties", "baseline_only", "candidate_only", "neither")
    report["overall"].update(
        {field: sum(task[field] for task in report["tasks"]) for field in fields}
    )
    report["changed_or_missing_cases"] = {
        field: cases[field] for field in fields if field != "ties"
    }
    return report


def _control_repeat(baseline, repeat):
    fields = ("packet_sha256", "answer_sha256")
    paired = baseline.keys() & repeat.keys()
    outcomes = Counter()
    hashes = {field: Counter() for field in fields}
    for key in paired:
        before, after = baseline[key], repeat[key]
        for field in fields:
            if before.get(field) and after.get(field):
                hashes[field]["comparable"] += 1
                hashes[field]["changed"] += before[field] != after[field]
        if before.get("value") != after.get("value"):
            outcomes["changed"] += 1
            if before.get("value") is None or after.get("value") is None:
                outcomes["changed_with_missing_score"] += 1
            if before.get("answer_sha256") and after.get("answer_sha256"):
                answer_changed = before["answer_sha256"] != after["answer_sha256"]
                outcomes[
                    "changed_with_different_answer"
                    if answer_changed
                    else "changed_with_same_answer"
                ] += 1
    return {
        "paired_trial_receipts": len(paired),
        "hashes": {
            field: {key: counts[key] for key in ("comparable", "changed")}
            for field, counts in hashes.items()
        },
        "outcomes": {
            key: outcomes[key]
            for key in (
                "changed",
                "changed_with_missing_score",
                "changed_with_same_answer",
                "changed_with_different_answer",
            )
        },
    }


def replay(directory, ledger, prior_directory, *, run=None, fresh_controls=("seed4k", "manual4k")):
    prior = _json(prior_directory, "manifest.json")
    frozen = _json(prior_directory, "frozen.json")
    old_trials = _load_trials(prior_directory, historical=True)
    new_trials = _load_trials(directory)
    manifest = _json(directory, "manifest.json") if (directory / "manifest.json").exists() else {}
    run = run or manifest.get("run", "dec03-efficient-reader-v1")
    if run == prior["run"]:
        raise ValueError("Current and historical runs must be different")
    if manifest.get("run", run) != run:
        raise ValueError("Explicit run disagrees with the trial manifest")
    current, historical, budget = _ledger(ledger, run, prior["run"])
    prior_roster = tuple(map(_key, prior["dev"]))
    prior_controls = {}
    prior_grades = {}
    for name in ("seed", "manual"):
        digest = signature(frozen[name])
        grades = old_trials["dev", digest]
        if grades.keys() != set(prior_roster):
            raise ValueError(f"Historical {name} receipts disagree with the frozen dev roster")
        prior_grades[name] = grades
        prior_controls[name] = _arm_report(
            prior_roster,
            grades,
            [
                row
                for row in historical
                if row["candidate_hash"] == digest and row["case_id"].startswith("dev/")
            ],
        )

    splits = {}
    declared = dict(manifest.get("arms", {}))
    if (directory / "frozen.json").is_file():
        frozen_arms = _json(directory, "frozen.json")["arms"]
        declared["dev"] = sorted(set(declared.get("dev", ())) | set(frozen_arms))
    split_names = {"dev"} | {split for split, _ in new_trials} | declared.keys()
    if manifest.get("train"):
        split_names.add("train")
    attributed = set()
    for split in sorted(split_names):
        arms = {arm for row_split, arm in new_trials if row_split == split}
        arms.update(declared.get(split, ()))
        if split in manifest:
            roster = tuple(map(_key, manifest[split]))
            roster_source = "run_manifest"
        elif split == "dev":
            roster = prior_roster
            roster_source = "historical_manifest"
        else:
            roster = tuple(
                dict.fromkeys(key for arm in sorted(arms) for key in new_trials[split, arm])
            )
            roster_source = "observed_trial_union"
        if not roster:
            raise ValueError(f"No roster available for {split}")
        reports = {}
        for arm in sorted(arms):
            grades = new_trials[split, arm]
            rows = []
            for index, row in enumerate(current):
                if row["case_id"].startswith(split + "/") and row["stage"].endswith("." + arm):
                    if index in attributed:
                        raise ValueError(f"Ambiguous ledger stage for {split}/{arm}")
                    attributed.add(index)
                    rows.append(row)
            reports[arm] = _arm_report(roster, grades, rows)
        baselines = {
            f"fresh_{arm}": new_trials[split, arm] for arm in fresh_controls if arm in arms
        }
        if split == "dev":
            if set(roster) != set(prior_roster):
                raise ValueError("Development roster disagrees with historical controls")
            baselines.update({f"prior_{name}": grades for name, grades in prior_grades.items()})
        splits[split] = {
            "planned_cases": len(roster),
            "roster_source": roster_source,
            "arms": reports,
            "paired_quality": {
                label: {
                    arm: _comparison(roster, baseline, new_trials[split, arm])
                    for arm in sorted(arms)
                    if new_trials[split, arm] is not baseline
                }
                for label, baseline in baselines.items()
            },
        }
    return {
        "run": run,
        "historical_run": prior["run"],
        "historical_dev_controls": prior_controls,
        "same_candidate_dev_repeats": {
            name: _control_repeat(prior_grades[name], new_trials["dev", name + "4k"])
            for name, control in prior_controls.items()
            if name + "4k" in fresh_controls
            and splits["dev"]["arms"].get(name + "4k", {}).get("candidate_sha256")
            == control["candidate_sha256"]
        },
        "splits": splits,
        "budget": budget,
        "unattributed_run_ledger": _resources(
            [row for index, row in enumerate(current) if index not in attributed]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "ledger", "prior_directory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--run")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--fresh-control", action="append", help="Current arm to use as a baseline."
    )
    args = parser.parse_args()
    options = {"fresh_controls": args.fresh_control} if args.fresh_control else {}
    report = replay(args.directory, args.ledger, args.prior_directory, run=args.run, **options)
    if args.output:
        write_json(args.output, report)
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
