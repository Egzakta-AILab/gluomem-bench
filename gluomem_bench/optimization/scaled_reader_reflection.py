"""Prospective, aggregate-only GEPA reflection over one fixed-rank reader."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

from . import campaign, metering
from .multitask_grading import build_grader
from .multitask_live import LiveEvaluation, digest, key
from .multitask_objective import TaskKey, objective
from .multitask_search import _QuietLogger
from .scaled_campaign_report import (
    _compare,
    _json_rows,
    _meter_rows,
    _question_audit,
    _stage,
    _usage,
    robustness,
)
from .scaled_dense_live import _Candidate, _resources
from .scaled_panels import build_panels
from .scaled_rank import BYTE_BUDGET, RankCache

RUN = "dec03-scaled-reader-reflection-v1"
RECOVERY_RUN = "dec03-scaled-reader-reflection-recovery-v1"
CAP = 1_550_000
WORKERS = 3
MUTATIONS = 2
PHASES = {"discovery": 64, "validation": 128, "confirmation": 448}
TEACHER_BYTES = 16_384
TEACHER_OUTPUT = 700
EPSILON = 1e-12


class _BoundedTeacherLedger:
    """Reserve for the bounded aggregate envelope and settle canonically."""

    def __init__(self, ledger, hold):
        self.ledger = ledger
        self.run = ledger.run
        self.hold = hold

    def reserve(self, role, model, payload_hash, _hold):
        if role != "teacher" or model != campaign.TEACHER:
            raise ValueError("Only the aggregate Terra envelope uses this reservation")
        with closing(self.connect()) as db:
            attempted = db.execute(
                "SELECT COUNT(*) FROM optimization_usage WHERE run=? AND role='teacher'",
                (self.run,),
            ).fetchone()[0]
        if attempted >= MUTATIONS:
            raise RuntimeError("Frozen teacher attempt budget exhausted before dispatch")
        return self.ledger.reserve(role, model, payload_hash, self.hold)

    def settle(self, *args, **kwargs):
        return self.ledger.settle(*args, **kwargs)

    def connect(self):
        return self.ledger.connect()


def _teacher(ledger, credential, settings, parent, trace, avoided):
    content = {
        "fixed_retrieval": settings,
        "current_reader": parent,
        "aggregate_training_feedback": trace,
        "previous_proposals": avoided,
    }
    messages = [
        {
            "role": "system",
            "content": (
                "Write one new general-purpose memory reader instruction of 50–105 words. "
                "Improve use of the supplied records by addressing patterns in the aggregate "
                "training grades. Keep behavior applicable across domains and requests. "
                "Do not mention datasets, evaluation, metrics, model names, or tools. "
                "Output only the new plain-text instruction."
            ),
        },
        {"role": "user", "content": json.dumps(content, ensure_ascii=False, allow_nan=False)},
    ]
    size = len(json.dumps(messages, ensure_ascii=True).encode())
    if size > TEACHER_BYTES:
        raise ValueError("Aggregate-only teacher messages exceed their frozen envelope")
    # A bounded, text-only JSON request uses a conservative byte-based allowance plus
    # room for provider framing. The canonical rates and settle checks remain in force.
    input_allowance = size * 8 + 8192
    hold = campaign.TEACHER_RATES.charge(input_allowance, TEACHER_OUTPUT)
    teacher = metering.MeteredModel(
        role="teacher",
        key=credential,
        model=campaign.TEACHER,
        rates=campaign.TEACHER_RATES,
        client=metering.post_json,
        ledger=_BoundedTeacherLedger(ledger, hold),
    )
    with metering.trace_scope("reflection.reader.propose", candidate=parent):
        return teacher(messages, max_output_tokens=TEACHER_OUTPUT).strip()


def _aggregate(report):
    rows = []
    for row in report["strata"]:
        failures = row["failures"]
        rows.append(
            {
                "task": row["task"],
                "utility": round(row["fitness"], 4),
                "questions": row["count"],
                "history_groups": row["groups"],
                "ungraded": failures["ungraded"],
                "empty_context": failures["empty_packet"],
                "incomplete_evidence": failures["incomplete_annotated_evidence"],
                "failure_with_complete_evidence": failures["failed_with_all_annotated_evidence"],
            }
        )
    return rows


def _reader_prompt(candidate, excluded):
    if (
        not 30 <= len(candidate) <= 900
        or candidate.casefold() in excluded
        or re.search(
            r"\b(?:locomo|longmemeval|memoryagentbench|beam|deepseek|gepa|benchmark)\b",
            candidate,
            re.IGNORECASE,
        )
        or any(ord(char) < 32 and char not in "\n\t" for char in candidate)
    ):
        raise ValueError("Duplicate, malformed, or benchmark-specific reader instruction")
    return candidate


def _gepa(seed, seed_report, controls, evaluate, reflect, out):
    from gepa import optimize
    from gepa.core.adapter import EvaluationBatch

    reports = {seed: seed_report}
    proposals = []
    fatal_reflection = False
    cells = tuple((row["dataset"], row["task"]) for row in seed_report["strata"])
    blocked = {instruction.casefold() for instruction in controls}

    class Adapter:
        propose_new_texts = None

        def evaluate(self, batch, candidate, capture_traces=False):
            prompt = candidate["reader"]
            if prompt not in reports:
                if len(reports) > MUTATIONS:
                    raise RuntimeError("Reader reflection exceeded its frozen discovery budget")
                reports[prompt] = evaluate(prompt, f"mutation-{len(reports)}")
            lookup = {(row["dataset"], row["task"]): row for row in reports[prompt]["strata"]}
            return EvaluationBatch(
                [lookup[cell] for cell in batch],
                [lookup[cell]["fitness"] for cell in batch],
                [lookup[cell] for cell in batch] if capture_traces else None,
            )

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {"reader": _aggregate({"strata": eval_batch.trajectories})}

    def propose(candidate, reflective_dataset, components_to_update):
        nonlocal fatal_reflection
        if len(proposals) >= MUTATIONS or fatal_reflection:
            return {}
        parent = candidate["reader"]
        entry = {"parent": parent, "attempt": len(proposals) + 1, "status": "dispatch_started"}
        proposals.append(entry)
        campaign.write_json(out / "proposals.json", proposals)
        try:
            prior = [row["prompt"] for row in proposals if "prompt" in row]
            prompt = reflect(parent, reflective_dataset["reader"], prior)
        except Exception as error:
            # GEPA can retry a proposer exception. Account for the opportunity before
            # dispatch and stop on any ambiguous provider/receipt failure.
            fatal_reflection = True
            entry["status"] = "dispatch_error"
            entry["rejected"] = type(error).__name__
            response = {}
        else:
            try:
                entry["prompt"] = _reader_prompt(prompt, blocked)
            except ValueError as error:
                entry["status"] = "invalid_proposal"
                entry["rejected"] = type(error).__name__
                response = {}
            else:
                blocked.add(prompt.casefold())
                entry["status"] = "accepted_for_discovery"
                response = {"reader": prompt}
        campaign.write_json(out / "proposals.json", proposals)
        return response

    # Instance selection happens solely on training cells. The final dispatch
    # decision separately follows the frozen robust discovery criterion.
    result = optimize(
        seed_candidate={"reader": seed},
        trainset=list(cells),
        valset=list(cells),
        adapter=Adapter(),
        custom_candidate_proposer=propose,
        candidate_selection_strategy="pareto",
        frontier_type="instance",
        reflection_minibatch_size=len(cells),
        max_metric_calls=len(cells) * 12,
        stop_callbacks=lambda state: fatal_reflection or len(proposals) >= MUTATIONS,
        skip_perfect_score=False,
        track_best_outputs=False,
        logger=_QuietLogger(),
        seed=42,
    )
    winner = max(reports, key=lambda prompt: robustness(reports[prompt]))
    return winner, {
        "gepa_version": metadata.version("gepa"),
        "metric_calls": result.total_metric_calls,
        "gepa_admitted_prompts": [candidate["reader"] for candidate in result.candidates],
        "proposals": proposals,
        "scored": [
            {"instructions": prompt, "robust": robustness(report), "objective": report}
            for prompt, report in reports.items()
        ],
        "winner": winner,
        "winner_robust": robustness(reports[winner]),
    }


def _frozen(directory):
    path = directory / "reader-reflection" / "freeze.json"
    frozen = json.loads(path.read_bytes())
    for artifact, digest_value in frozen["input_hashes"].items():
        if hashlib.sha256((directory / artifact).read_bytes()).hexdigest() != digest_value:
            raise ValueError("Primary discovery inputs have changed since preregistration")
    if (
        frozen["run"] != RUN
        or frozen["stages"] != PHASES
        or metering.micros(frozen["budget_usd"]) != CAP
        or frozen["max_workers"] != WORKERS
        or frozen["packet_bytes"] != BYTE_BUDGET
        or frozen["new_prompts_limit"] != MUTATIONS
        or frozen["reader_model"] != campaign.STUDENT
        or frozen["grader_model"] != campaign.STUDENT
    ):
        raise ValueError("Adaptive reader settings differ from preregistration")
    return frozen, hashlib.sha256(path.read_bytes()).hexdigest()


def _cached_grades(directory, configuration, phase, expected, *, wait_seconds=5400):
    live = directory / "live"
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        starts = [
            row
            for row in _json_rows(live, "candidate-starts.jsonl")
            if row["arm"].startswith(f"outcome.{phase}.") and row["configuration"] == configuration
        ]
        if len(starts) > 1:
            raise ValueError("The canonical fixed-rank control has duplicate arms")
        if starts:
            arm, candidate = starts[0]["arm"], starts[0]["candidate"]
            grades = {}
            for row in _json_rows(live, "trials.jsonl"):
                if row["arm"] != arm:
                    continue
                item = TaskKey(*(row[field] for field in ("dataset", "task", "group", "example")))
                if item in grades or item not in expected or row["candidate"] != candidate:
                    raise ValueError("Invalid canonical matched-control receipt")
                grades[item] = row
            if grades.keys() == expected:
                return arm, grades
        time.sleep(15)
    raise TimeoutError("Canonical fixed-rank control remains incomplete")


def _gate(roster, control, tested):
    pairs = tuple(
        item
        for item in roster
        if control.get(item, {}).get("value") is not None
        and tested.get(item, {}).get("value") is not None
    )
    all_tasks = {(item.dataset, item.task) for item in roster}
    if {(item.dataset, item.task) for item in pairs} != all_tasks:
        return {"pass": False, "pairs": len(pairs), "reason": "Incomplete native task coverage"}
    old, new = (
        objective(pairs, {item: rows[item] for item in pairs}) for rows in (control, tested)
    )
    macro = new["fitness"] - old["fitness"]
    robust = robustness(new) - robustness(old)
    family = {name: score - old["datasets"][name] for name, score in new["datasets"].items()}
    return {
        "pass": macro > EPSILON
        and robust > EPSILON
        and all(delta >= -0.05 - EPSILON for delta in family.values()),
        "pairs": len(pairs),
        "macro_delta": macro,
        "robust_delta": robust,
        "family_deltas": family,
    }


def _discovery_seed_report(cached):
    """Restore the native objective hidden by the campaign's robust fitness key."""
    native = {**cached, "fitness": cached["macro_fitness"]}
    if abs(robustness(native) - cached["fitness"]) > EPSILON:
        raise ValueError("Cached seed robust objective does not match its native components")
    return native


def run(directory, roots, *, recovery=False):
    freeze, fingerprint = _frozen(directory)
    out = directory / "reader-reflection"
    run_name, cap, workers = RUN, CAP, WORKERS
    if recovery:
        first = json.loads((out / "aborted-result.json").read_bytes())
        original = _meter_rows(campaign.DEFAULT_LEDGER, (RUN,))
        if first["status"] != "aborted_provider_receipt_bug" or not original:
            raise ValueError("A recovery run requires the reconciled aborted receipts")
        accounted = sum(row["held"] if row["actual"] is None else row["actual"] for row in original)
        cap = CAP - accounted
        if cap <= 0:
            raise RuntimeError("The prior settled spend and holds consumed the combined budget")
        run_name, workers = RECOVERY_RUN, 2
        out = out / "recovery"
        out.mkdir(exist_ok=False)
        campaign.write_json(
            out / "preregistration.json",
            {
                "run": run_name,
                "same_comparator_rosters_and_gates": True,
                "original_freeze_sha256": fingerprint,
                "original_run": RUN,
                "combined_budget_micros": CAP,
                "original_settled_or_held_micros": accounted,
                "recovery_cap_micros": cap,
                "maximum_teacher_attempts": MUTATIONS,
                "maximum_simultaneous_calls": workers,
                "original_prompts_available_for_selection": 0,
            },
        )
    if any((out / name).exists() for name in ("trials.jsonl", "proposals.json", "usage.json")):
        raise ValueError("Reflection lane already started; prevent duplicate live dispatch")
    bench = Path(__file__).resolve().parents[2]
    _, discovery, validation, confirmation, _ = build_panels(roots, bench)
    cases = dict(zip(PHASES, (discovery, validation, confirmation), strict=True))
    rosters = {phase: tuple(map(key, rows)) for phase, rows in cases.items()}
    frozen_panels = json.loads((directory / "panels.json").read_bytes())
    if any(
        len(roster) != PHASES[phase] or [asdict(item) for item in roster] != frozen_panels[phase]
        for phase, roster in rosters.items()
    ):
        raise ValueError("Reflection lane must reuse precisely the frozen rosters")
    seed = freeze["seed_control"]
    control_config = seed["configuration"]
    rank = freeze["retrieval_policy"]
    manifest = json.loads((directory / "live" / "outcomes-manifest.json").read_bytes())
    discovery_reports = json.loads((directory / "live" / "discovery-results.json").read_bytes())
    controls = {
        name: next(
            row
            for row in discovery_reports["deduplicated_trials"]
            if row["configuration"] == configuration
        )
        for name, configuration in (
            ("strongest", control_config),
            ("matched_random", freeze["cached_random_control"]["configuration"]),
        )
    }
    seed_report = _discovery_seed_report(controls["strongest"])
    if abs(robustness(seed_report) - seed["discovery_robust"]) > EPSILON:
        raise ValueError("Cached seed objective differs from preregistration")
    core_run = "dec03-scaled-outcomes-v1"
    ledger = metering.Ledger(campaign.DEFAULT_LEDGER, run_name, cap, fingerprint)
    student = metering.MeteredModel(
        role="student",
        key=os.environ["OPENROUTER_API_KEY"],
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        client=metering.post_json,
        ledger=ledger,
    )
    grader = build_grader(roots, judge_model=campaign.STUDENT)
    credential = os.environ["OPENAI_API_KEY"]
    ranks = {}

    def evaluate(prompt, phase, name):
        if phase not in ranks:
            ranks[phase] = RankCache(cases[phase])
        arm = f"reflect.{phase}.{name}"
        candidate = _Candidate(prompt, rank)
        signature = digest(candidate.encode())
        eval_ = LiveEvaluation(
            student,
            grader,
            out,
            packet_factory=lambda case, _: ranks[phase].packet(case, rank),
            arm=arm,
            record_failures=True,
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            grades = dict(
                pool.map(lambda case: eval_.score_one(candidate, case, signature), cases[phase])
            )
        return arm, grades

    def discovery_eval(prompt, name):
        arm, grades = evaluate(prompt, "discovery", name)
        report = objective(rosters["discovery"], grades)
        campaign.write_json(
            out / f"{name}-discovery.json",
            {
                "arm": arm,
                "objective": report,
                "robust": robustness(report),
                "resources": _resources(run_name, arm),
            },
        )
        return report

    result = {"freeze_sha256": fingerprint}
    try:
        winner, training = _gepa(
            seed["instructions"],
            seed_report,
            manifest["reader_instructions"].values(),
            discovery_eval,
            lambda parent, trace, prior: _teacher(ledger, credential, rank, parent, trace, prior),
            out,
        )
        training["cached_controls"] = {
            name: {
                "robust": row["fitness"],
                "macro": row["macro_fitness"],
                "arm": row["arm"],
                "configuration": row["configuration"],
                "marginal_usd": 0,
            }
            for name, row in controls.items()
        }
        result["discovery"] = training
        campaign.write_json(out / "discovery-result.json", training)
        improves = training["winner_robust"] > seed["discovery_robust"] + EPSILON
        print(f"Reflection discovery gain: {improves}", flush=True)
        if not improves:
            result["status"] = "discovery_only_no_improvement"
        else:
            for phase in ("validation", "confirmation"):
                arm, grades = evaluate(winner, phase, "winner")
                roster = rosters[phase]
                base_arm, baseline = _cached_grades(directory, control_config, phase, set(roster))
                old, new = _resources(core_run, base_arm), _resources(run_name, arm)
                report = {
                    "matched_control": base_arm,
                    "adaptive_arm": arm,
                    "control_resources": old,
                    "marginal_resources": new,
                    "comparison": _compare(
                        roster, baseline, grades, old["reader"], new["reader"], robustness
                    ),
                }
                if phase == "validation":
                    report["predeclared_gate"] = _gate(roster, baseline, grades)
                result[phase] = report
                campaign.write_json(out / f"{phase}-result.json", report)
                if phase == "validation" and not report["predeclared_gate"]["pass"]:
                    result["status"] = "validation_only_gate_failed"
                    break
            else:
                result["status"] = "confirmation_complete"
        calls = _meter_rows(campaign.DEFAULT_LEDGER, (run_name,))
        result["marginal_usage"] = {
            role: _usage([row for row in calls if _stage(row) == role])
            for role in ("teacher", "reader", "grader")
        }
        result["unique_question_audit"] = _question_audit(calls)
        campaign.write_json(out / "result.json", result)
        return result
    finally:
        campaign.write_json(
            out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, run_name)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, action="append", type=Path)
    parser.add_argument("--recovery", action="store_true")
    args = parser.parse_args()
    run(args.campaign, args.data_dir, recovery=args.recovery)


if __name__ == "__main__":
    main()
