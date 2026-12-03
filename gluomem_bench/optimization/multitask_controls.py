"""Run fixed no-memory and annotated-support controls on the frozen live dev panel."""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from math import ceil
from pathlib import Path
from typing import Any

from . import campaign, metering
from .multitask_data import MemorySample, load_multitask_data
from .multitask_grading import build_grader
from .multitask_live import BYTE_LIMIT, SEED, LiveEvaluation, dated_units, digest, key, select_panel
from .multitask_objective import TaskKey, objective
from .multitask_search import Program, RetrievedEvidence

RUN = "dec03-multitask-reader-controls-v1"
CAP_MICRODOLLARS = 6_000_000
WORKERS = 6


def no_memory(case: MemorySample, program: Program) -> RetrievedEvidence:
    return RetrievedEvidence((), 0)


def has_annotated_support(case: MemorySample) -> bool:
    return (
        case.dataset in ("locomo", "beam_128k", "longmemeval_s_disjoint")
        and case.task not in ("abstention", "unanswerable", "adversarial")
        and bool(case.support_ids)
        and case.support_kind == "turn"
    )


def support_only(case: MemorySample, program: Program) -> RetrievedEvidence:
    if not has_annotated_support(case):
        raise ValueError("Support-only evidence needs an answerable example with native turn IDs")
    expected = set(case.support_ids)
    units = tuple(unit for unit in dated_units(case) if unit.id in expected)
    if {unit.id for unit in units} != expected or len(units) != len(expected):
        raise ValueError("Annotated source IDs must resolve uniquely")

    selected = []
    used = 0
    for unit in units:
        cost = len(unit.text.encode("utf-8")) + 1
        if used + cost <= BYTE_LIMIT:
            selected.append(unit)
            used += cost
    return RetrievedEvidence(tuple(selected), used)


PacketFactory = Callable[[MemorySample, Program], RetrievedEvidence]
ARMS: dict[str, PacketFactory] = {"no_memory": no_memory, "support_only": support_only}


def _read_receipts(path: Path, *, arm: str | None = None) -> dict[TaskKey, dict]:
    rows = {}
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            # The live process may still be appending its final line.
            continue
        if (
            row["split"] == "dev"
            and row["candidate"] == digest(SEED.encode())
            and row.get("arm") == arm
        ):
            identity = TaskKey(**{field: row[field] for field in TaskKey.__dataclass_fields__})
            rows[identity] = row
    return rows


def paired_comparison(roster: tuple[TaskKey, ...], control: dict, seed: dict) -> dict:
    paired = tuple(row for row in roster if row in control and row in seed)
    result: dict[str, Any] = {
        "roster": len(roster),
        "control_rows": sum(row in control for row in roster),
        "seed_rows": sum(row in seed for row in roster),
        "paired": len(paired),
    }
    if paired:
        first = objective(paired, {row: control[row] for row in paired})
        second = objective(paired, {row: seed[row] for row in paired})
        pairs = [
            row
            for row in paired
            if all(grade[row]["value"] is not None for grade in (control, seed))
        ]
        if any(control[row]["protocol"] != seed[row]["protocol"] for row in pairs):
            raise ValueError("Seed and control grading protocols differ")
        differences = [seed[row]["value"] - control[row]["value"] for row in pairs]
        result.update(
            control=first,
            seed=second,
            seed_minus_control=second["fitness"] - first["fitness"],
            graded_pairs=len(pairs),
            seed_higher=sum(diff > 0 for diff in differences),
            control_higher=sum(diff < 0 for diff in differences),
            tied=sum(diff == 0 for diff in differences),
        )
    return result


def compare(control_dir: Path, seed_trials: Path) -> dict:
    manifest = json.loads((control_dir / "manifest.json").read_text(encoding="utf-8"))
    seed = _read_receipts(seed_trials)
    reports = {}
    for arm in ARMS:
        control = _read_receipts(control_dir / "trials.jsonl", arm=arm)
        roster = tuple(
            TaskKey(**entry["key"])
            for entry in manifest["arms"][arm]
            if entry.get("coverage") != "empty"
        )
        report = paired_comparison(roster, control, seed)
        if arm == "support_only":
            for status in ("complete", "partial"):
                subset = tuple(
                    TaskKey(**entry["key"])
                    for entry in manifest["arms"][arm]
                    if entry["coverage"] == status
                )
                report[status] = paired_comparison(subset, control, seed)
            report["empty_budget_exclusions"] = sum(
                entry["coverage"] == "empty" for entry in manifest["arms"][arm]
            )
        reports[arm] = report
    empty = _read_receipts(control_dir / "trials.jsonl", arm="no_memory")
    annotated = _read_receipts(control_dir / "trials.jsonl", arm="support_only")
    reports["three_way"] = {}
    for label, coverage in (
        ("eligible", {"complete", "partial"}),
        ("complete", {"complete"}),
        ("partial", {"partial"}),
    ):
        roster = tuple(
            TaskKey(**row["key"])
            for row in manifest["arms"]["support_only"]
            if row["coverage"] in coverage
        )
        paired = tuple(row for row in roster if row in seed and row in empty and row in annotated)
        reports["three_way"][label] = {"roster": len(roster), "paired": len(paired)}
        if paired:
            reports["three_way"][label].update(
                {
                    arm: objective(paired, {row: grades[row] for row in paired})
                    for arm, grades in (
                        ("seed", seed),
                        ("no_memory", empty),
                        ("support_only", annotated),
                    )
                }
            )
    return reports


def stage_usage(ledger: Path, *, seed_run: str | None = None) -> dict:
    """Summarize actual reader and grader calls from the shared ledger."""
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            """SELECT stage, prompt, completion, actual, elapsed_ms
               FROM calls JOIN optimization_usage USING(id) WHERE run=?""",
            (RUN,),
        ).fetchall()
        if seed_run:
            rows.extend(
                db.execute(
                    """SELECT stage || '.seed', prompt, completion, actual, elapsed_ms
                       FROM calls JOIN optimization_usage USING(id)
                       WHERE run=? AND candidate_hash=? AND case_id LIKE 'dev/%'
                       AND stage IN ('joint.answer', 'joint.grade')""",
                    (seed_run, digest(SEED.encode())),
                ).fetchall()
            )
    usage = {}
    for stage in sorted({row[0] for row in rows}):
        events = [row for row in rows if row[0] == stage]
        times = sorted(row[4] for row in events if row[4] is not None)
        usage[stage] = {
            "requests": len(events),
            "input_tokens": sum(row[1] or 0 for row in events),
            "output_tokens": sum(row[2] or 0 for row in events),
            "accounted_usd": sum(row[3] or 0 for row in events) / 1_000_000,
            "received_p95_ms": times[ceil(0.95 * len(times)) - 1] if times else None,
        }
    return usage


def build_manifest(main_manifest: dict, panel: tuple[MemorySample, ...]) -> dict:
    if (
        main_manifest["dev"] != [asdict(key(case)) for case in panel]
        or main_manifest["seed"] != asdict(SEED)
        or main_manifest["student"] != campaign.STUDENT
        or main_manifest["bytes"] != BYTE_LIMIT
        or main_manifest["output_tokens"] != 768
        or len(panel) != 64
    ):
        raise ValueError(
            "Control panel and serving configuration must match the frozen 64-case run"
        )
    arms: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    for case in panel:
        arms["no_memory"].append({"key": asdict(key(case))})
        if has_annotated_support(case):
            packet = support_only(case, SEED.program)
            complete = set(case.support_ids) <= set(packet.ids)
            coverage = "complete" if complete else "partial" if packet.ids else "empty"
            arms["support_only"].append(
                {
                    "key": asdict(key(case)),
                    "coverage": coverage,
                    "bytes": packet.bytes_used,
                    "annotated": len(case.support_ids),
                    "packed": len(packet.ids),
                }
            )
    return {
        "source_run": main_manifest["run"],
        "source_manifest_sha256": digest(json.dumps(main_manifest, sort_keys=True)),
        "run": RUN,
        "seed": asdict(SEED),
        "student": campaign.STUDENT,
        "bytes": BYTE_LIMIT,
        "output_tokens": main_manifest["output_tokens"],
        "cap_microdollars": CAP_MICRODOLLARS,
        "workers": WORKERS,
        "arms": arms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, action="append", default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    seed_trials = args.main_dir / "trials.jsonl"
    main_manifest = json.loads((args.main_dir / "manifest.json").read_text(encoding="utf-8"))

    def write_comparison() -> None:
        campaign.write_json(args.out / "paired.json", compare(args.out, seed_trials))
        usage = stage_usage(campaign.DEFAULT_LEDGER, seed_run=main_manifest["run"])
        campaign.write_json(args.out / "stage-usage.json", usage)

    if args.compare_only:
        write_comparison()
        return
    data = load_multitask_data(args.data_dir, per_task=24, beam_histories=20, prefer_support=False)
    if data.inventory != main_manifest["dataset_hashes"]:
        raise ValueError("Local benchmark inventory has changed since the frozen live panel")
    panel = select_panel(data.samples, "dev", 16)
    manifest = build_manifest(main_manifest, panel)
    args.out.mkdir(exist_ok=False, parents=True)
    campaign.write_json(args.out / "manifest.json", manifest)
    if not args.live:
        return

    grader = build_grader(args.data_dir, judge_model=campaign.STUDENT)
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER,
        RUN,
        CAP_MICRODOLLARS,
        digest(json.dumps(manifest, sort_keys=True)),
    )
    student = metering.MeteredModel(
        role="student",
        key=os.environ["OPENROUTER_API_KEY"],
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        client=metering.post_json,
        ledger=ledger,
    )
    evaluators = {
        arm: LiveEvaluation(student, grader, args.out, packet_factory=factory, arm=arm)
        for arm, factory in ARMS.items()
    }
    evaluators["support_only"].lock = evaluators["no_memory"].lock
    support_keys = {
        TaskKey(**entry["key"])
        for entry in manifest["arms"]["support_only"]
        if entry["coverage"] != "empty"
    }
    support = tuple(case for case in panel if key(case) in support_keys)
    jobs = [
        (arm, case) for arm, cases in zip(ARMS, (panel, support), strict=True) for case in cases
    ]
    random.Random(42).shuffle(jobs)

    def run(job):
        arm, case = job
        evaluators[arm].score(SEED, (case,))

    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(run, jobs))
        result = {
            arm: objective(
                tuple(map(key, cases)), _read_receipts(args.out / "trials.jsonl", arm=arm)
            )
            for arm, cases in zip(ARMS, (panel, support), strict=True)
        }
        result["support_coverage"] = dict(
            Counter(row["coverage"] for row in manifest["arms"]["support_only"])
        )
        campaign.write_json(args.out / "result.json", result)
    finally:
        campaign.write_json(
            args.out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )
        write_comparison()


if __name__ == "__main__":
    main()
