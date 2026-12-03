"""Run and pair empty-memory arms on the frozen scaled confirmation roster."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path

from . import campaign, metering
from .multitask_contrast import paired_report
from .multitask_grading import build_grader
from .multitask_live import SEED, LiveEvaluation, digest, key
from .multitask_objective import TaskKey, objective
from .multitask_search import RetrievedEvidence
from .scaled_campaign_report import _json_rows, _leave_one_group_out, _objective_bounds
from .scaled_panels import build_panels

RUN = "dec03-scaled-empty-memory-v1"
CAP = 1_500_000
WORKERS = 3
EMPTY = RetrievedEvidence((), 0)


@dataclass(frozen=True)
class Candidate:
    instructions: str

    @property
    def program(self):
        return "empty"

    def encode(self):
        return json.dumps(
            {"instructions": self.instructions, "program": self.program}, sort_keys=True
        )


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _closed_arm(directory, arm, roster, candidate):
    allowed = set(roster)
    receipts = {}
    for row in _json_rows(directory, "trials.jsonl"):
        if row["arm"] != arm:
            continue
        item = TaskKey(*(row[field] for field in ("dataset", "task", "group", "example")))
        if item not in allowed or item in receipts or row["candidate"] != candidate:
            raise ValueError(f"Unexpected or duplicate receipt for {arm}")
        receipts[item] = row
    return receipts


def _primary_selection(directory):
    manifest = _read(directory / "live" / "outcomes-manifest.json")
    freeze = _read(directory / "live" / "confirmation-manifest.json")
    if manifest["model"] != campaign.STUDENT or manifest["judge_model"] != campaign.STUDENT:
        raise ValueError("Primary model and native judge must match the pinned DeepSeek SKU")
    selection = freeze["validation_selection"]["selected"]
    arms = {name: freeze["frozen_arms"][name] for name in dict.fromkeys(("base", selection))}
    instructions = {
        name: manifest["reader_instructions"][configuration["reader"]]
        for name, configuration in arms.items()
    }
    if instructions["base"] != SEED.instructions:
        raise ValueError("Main baseline reader has changed")
    return selection, arms, instructions


def _readers(directory, model, grader, cases, instructions, known):
    for prompt in dict.fromkeys(instructions.values()):
        if prompt in known:
            continue
        arm = f"memory-off.confirmation.{len(known):02d}"
        candidate = Candidate(prompt)
        signature = digest(candidate.encode())
        known[prompt] = {"arm": arm, "candidate": signature}
        campaign.write_json(directory / "empty-arms.json", list(known.values()))
        evaluator = LiveEvaluation(
            model, grader, directory, packet_factory=lambda *_: EMPTY, arm=arm, record_failures=True
        )
        score = partial(evaluator.score_one, candidate, signature=signature)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for count, _ in enumerate(pool.map(score, cases), 1):
                if count % 48 == 0 or count == len(cases):
                    print(f"{arm}: {count}/{len(cases)} receipts", flush=True)
        receipts = _closed_arm(directory, arm, tuple(map(key, cases)), signature)
        if len(receipts) != len(cases) or any(row["bytes"] != 0 for row in receipts.values()):
            raise ValueError("Empty-memory arm must have a zero-byte receipt per frozen question")
        campaign.write_json(
            directory / f"{arm}-complete.json",
            {"arm": arm, "statuses": dict(Counter(row["status"] for row in receipts.values()))},
        )


def _wait_for_freeze(root, wait_minutes):
    deadline = time.monotonic() + wait_minutes * 60
    while not (root / "live" / "confirmation-manifest.json").is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("Primary validation has yet to freeze its selected reader")
        time.sleep(15)
    return _primary_selection(root)


def run(root, roots, wait_minutes):
    directory = root / "memory-value"
    panels_path = root / "panels.json"
    panels = _read(panels_path)
    identities = [
        TaskKey(**entry)
        for name in ("discovery", "validation", "confirmation")
        for entry in panels[name]
    ]
    if len(identities) != 640 or len(set(identities)) != 640:
        raise ValueError("Every live request must reuse the existing 640-question roster")
    roster = tuple(TaskKey(**entry) for entry in panels["confirmation"])
    if len(roster) != 448:
        raise ValueError("Expected the original 448-question confirmation roster")
    primary = _read(root / "live" / "outcomes-manifest.json")
    if primary["rosters"]["confirmation"] != panels["confirmation"]:
        raise ValueError("Primary outcome roster differs from the isolated control roster")
    if primary["model"] != campaign.STUDENT or primary["judge_model"] != campaign.STUDENT:
        raise ValueError("Primary model and judge must match the pinned DeepSeek SKU")
    if primary["reader_instructions"]["seed"] != SEED.instructions:
        raise ValueError("Base reader instructions differ from the main run")
    _, _, _, cases, _ = build_panels(roots, Path(__file__).resolve().parents[2])
    if tuple(map(key, cases)) != roster:
        raise ValueError("Reconstructed cases differ from the frozen confirmation roster")
    freeze = {
        "run": RUN,
        "questions": len(roster),
        "new_unique_questions": 0,
        "panel_sha256": sha256(panels_path.read_bytes()).hexdigest(),
        "preregistration_sha256": sha256(
            (directory / "preregistration.md").read_bytes()
        ).hexdigest(),
        "workers": WORKERS,
        "combined_cap_usd": CAP / 1_000_000,
        "model": campaign.STUDENT,
        "grade_model": campaign.STUDENT,
        "bytes": 0,
    }
    if (directory / "freeze.json").exists():
        raise ValueError("Run is already frozen; inspect usage and arm receipts before retrying")
    campaign.write_json(directory / "freeze.json", freeze)
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER, RUN, CAP, digest(json.dumps(freeze, sort_keys=True))
    )
    try:
        model = metering.MeteredModel(
            role="student",
            key=os.environ["OPENROUTER_API_KEY"],
            model=campaign.STUDENT,
            rates=campaign.STUDENT_RATES,
            client=metering.post_json,
            ledger=ledger,
        )
        grader = build_grader(roots, judge_model=campaign.STUDENT)
        known = {}
        _readers(directory, model, grader, cases, {"base": SEED.instructions}, known)
        selected, configurations, instructions = _wait_for_freeze(root, wait_minutes)
        _readers(directory, model, grader, cases, instructions, known)
        campaign.write_json(
            directory / "comparison-manifest.json",
            {
                "selected": selected,
                "arms": {
                    name: {"configuration": configurations[name], **known[prompt]}
                    for name, prompt in instructions.items()
                },
            },
        )
    finally:
        campaign.write_json(
            directory / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )


def compare(root):
    directory = root / "memory-value"
    comparison = _read(directory / "comparison-manifest.json")
    roster = tuple(TaskKey(**entry) for entry in _read(root / "panels.json")["confirmation"])
    starts = {}
    for row in _json_rows(root / "live", "candidate-starts.jsonl"):
        if row["arm"].startswith("outcome.confirmation."):
            signature = json.dumps(row["configuration"], sort_keys=True)
            if signature in starts:
                raise ValueError("Primary confirmation arm has duplicate start receipts")
            starts[signature] = row
    results = {}
    for name, control in comparison["arms"].items():
        original = starts[json.dumps(control["configuration"], sort_keys=True)]
        on = _closed_arm(root / "live", original["arm"], roster, original["candidate"])
        off = _closed_arm(directory, control["arm"], roster, control["candidate"])
        if len(on) != len(roster) or len(off) != len(roster):
            raise RuntimeError("Need all primary and empty-memory grade receipts for comparison")
        off_score, on_score = (objective(roster, receipts) for receipts in (off, on))
        paired = paired_report(roster, off, on)
        count_fields = ("wins", "ties", "losses", "baseline_only", "candidate_only", "neither")
        for family, details in paired["datasets"].items():
            strata = [item for item in paired["tasks"] if item["dataset"] == family]
            details.update({field: sum(item[field] for item in strata) for field in count_fields})
            details["working_objective_delta"] = (
                on_score["datasets"][family] - off_score["datasets"][family]
            )
        paired["overall"].update(
            {field: sum(item[field] for item in paired["tasks"]) for field in count_fields}
        )
        results[name] = {
            "memory_on_arm": original["arm"],
            "memory_off_arm": control["arm"],
            "paired": paired,
            "working": {"off": off_score, "on": on_score},
            "missing_grade_bounds": _objective_bounds(roster, off, on),
            "leave_one_group_out": _leave_one_group_out(roster, off, on),
        }
    campaign.write_json(
        directory / "results.json",
        {
            "selected": comparison["selected"],
            "questions_per_arm": len(roster),
            "empty_reader_usage": _read(directory / "usage.json")["run"],
            "results": results,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "compare"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-dir", action="append", type=Path)
    parser.add_argument("--wait-minutes", type=int, default=60)
    args = parser.parse_args()
    if args.phase == "run":
        run(args.out, args.data_dir, args.wait_minutes)
    else:
        compare(args.out)


if __name__ == "__main__":
    main()
