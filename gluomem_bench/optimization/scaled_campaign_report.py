"""Reconstruct the scaled campaign from frozen, redacted local receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import perf_counter

from .multitask_contrast import paired_report
from .multitask_objective import TaskKey, objective

RUNS = ("dec03-scaled-rank-v1", "dec03-scaled-outcomes-v1")
QUESTION_LIMIT = 640
FAMILY_DROP_LIMIT = 0.05
READER_GROWTH_LIMIT = 0.10
_EPSILON = 1e-12


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values, percent):
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        return None
    return ordered[math.ceil(len(ordered) * percent / 100) - 1]


def _meter_rows(ledger: Path, runs=RUNS):
    uri = ledger.resolve().as_uri() + "?mode=ro"
    placeholders = ", ".join("?" for _ in runs)
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [
            dict(row)
            for row in db.execute(
                f"""SELECT run, role, stage, case_id, candidate_hash, status, elapsed_ms,
                           accounting, actual, held, prompt, completion, served_model,
                           cached_tokens, reasoning_tokens, standard_estimate_micros
                    FROM optimization_usage AS u
                    JOIN calls USING(id)
                    LEFT JOIN optimization_receipts USING(id)
                    WHERE u.run IN ({placeholders}) ORDER BY u.id""",
                runs,
            )
        ]


def _question(tag):
    parts = (tag or "").split("/", 2)
    return tuple(parts[1:]) if len(parts) == 3 else None


def _stage(row):
    if row["role"] == "teacher":
        return "teacher"
    parts = set(row["stage"].split("."))
    if {"grade", "grader", "judge"} & parts:
        return "grader"
    if {"answer", "reader", "read"} & parts:
        return "reader"
    return "other"


def _split(row):
    if _question(row["case_id"]):
        return row["case_id"].split("/", 1)[0]
    return "unscoped"


def _usage(rows):
    settled = [row for row in rows if row["actual"] is not None]
    pending = [row for row in rows if row["actual"] is None]

    def total(key):
        return sum(row[key] or 0 for row in settled)

    return {
        "requests": len(rows),
        "settled": len(settled),
        "pending": len(pending),
        "request_questions": len({q for row in rows if (q := _question(row["case_id"]))}),
        "settled_usd_or_teacher_ceiling": total("actual") / 1_000_000,
        "pending_usd_ceiling": sum(row["held"] for row in pending) / 1_000_000,
        "teacher_usd_standard_estimate": (
            total("standard_estimate_micros") / 1_000_000
            if any(row["standard_estimate_micros"] is not None for row in settled)
            else None
        ),
        "input_tokens": total("prompt"),
        "output_tokens": total("completion"),
        "total_tokens": total("prompt") + total("completion"),
        "cached_input_tokens": total("cached_tokens"),
        "reasoning_tokens": total("reasoning_tokens"),
        "p50_ms": _percentile((row["elapsed_ms"] for row in settled), 50),
        "p95_ms": _percentile((row["elapsed_ms"] for row in settled), 95),
        "by_accounting": dict(Counter(row["accounting"] for row in settled)),
        "served_skus": sorted({row["served_model"] for row in settled if row["served_model"]}),
    }


def _question_audit(rows):
    by_state = defaultdict(set)
    by_run = defaultdict(set)
    by_split = defaultdict(set)
    unscoped = Counter()
    for row in rows:
        question = _question(row["case_id"])
        if not question:
            unscoped[_stage(row)] += 1
            continue
        by_state["attempted"].add(question)
        by_run[row["run"]].add(question)
        by_split[_split(row)].add(question)
        cost = row["actual"]
        if cost is None:
            by_state["pending"].add(question)
        else:
            by_state["settled"].add(question)
            if cost > 0:
                by_state["positive_charge"].add(question)

    attempted = len(by_state["attempted"])
    missing_scope = sum(n for stage, n in unscoped.items() if stage != "teacher")
    return {
        "question_key": "dataset and example ID, deduplicated across policies, stages and runs",
        "limit": QUESTION_LIMIT,
        "unique_dispatched": attempted,
        "unique_settled": len(by_state["settled"]),
        "unique_positive_charge": len(by_state["positive_charge"]),
        "unique_with_ambiguous_pending": len(by_state["pending"]),
        "bounds_unique_paid_including_pending": [
            len(by_state["positive_charge"]),
            len(by_state["positive_charge"] | by_state["pending"]),
        ],
        "unique_dispatched_by_run": {key: len(value) for key, value in sorted(by_run.items())},
        "unique_dispatched_by_split": {key: len(value) for key, value in sorted(by_split.items())},
        "unscoped_requests": dict(sorted(unscoped.items())),
        "pass": attempted <= QUESTION_LIMIT and missing_scope == 0,
    }


def _filled(roster, grades, replacement):
    seen_protocol = {
        (key.dataset, key.task): grades[key]["protocol"]
        for key in roster
        if grades.get(key, {}).get("value") is not None
    }
    return {
        key: (
            grades[key]
            if grades.get(key, {}).get("value") is not None
            else {"value": replacement, "protocol": seen_protocol.get((key.dataset, key.task))}
        )
        for key in roster
    }


def _objective_bounds(roster, baseline, candidate):
    left_lo, left_hi = (objective(roster, _filled(roster, baseline, n)) for n in (0, 1))
    right_lo, right_hi = (objective(roster, _filled(roster, candidate, n)) for n in (0, 1))
    return {
        "benchmark_task_group_macro": [
            right_lo["fitness"] - left_hi["fitness"],
            right_hi["fitness"] - left_lo["fitness"],
        ],
        "datasets": {
            name: [
                right_lo["datasets"][name] - left_hi["datasets"][name],
                right_hi["datasets"][name] - left_lo["datasets"][name],
            ]
            for name in left_lo["datasets"]
        },
        "robust_objective": [
            robustness(right_lo) - robustness(left_hi),
            robustness(right_hi) - robustness(left_lo),
        ],
    }


def _leave_one_group_out(roster, baseline, candidate):
    universe = {(k.dataset, k.group) for k in roster}
    cells = {(k.dataset, k.task) for k in roster}
    deltas = []
    for excluded in sorted(universe):
        keep = tuple(k for k in roster if (k.dataset, k.group) != excluded)
        if {(k.dataset, k.task) for k in keep} != cells:
            continue
        left, right = (
            objective(keep, {k: grades[k] for k in keep if k in grades})
            for grades in (baseline, candidate)
        )
        deltas.append(right["fitness"] - left["fitness"])
    return {
        "scope": "Descriptive benchmark/task/group macro sensitivity on the frozen predictions; "
        "missing grades score zero here. Exclusions that remove a complete task are skipped.",
        "source_groups": len(universe),
        "tested_exclusions": len(deltas),
        "skipped_exclusions": len(universe) - len(deltas),
        "min_delta": min(deltas, default=None),
        "max_delta": max(deltas, default=None),
    }


def _complete_reader(usage, n_questions):
    return usage["requests"] == usage["settled"] == usage["request_questions"] == n_questions


def _growth(baseline, candidate):
    if baseline:
        return candidate / baseline - 1
    return 0.0 if candidate == 0 else None


def _compare(roster, baseline, candidate, baseline_reader, reader, robust):
    paired = paired_report(roster, baseline, candidate)
    old, new = (objective(roster, rows) for rows in (baseline, candidate))
    for name, details in paired["datasets"].items():
        tasks = [task for task in paired["tasks"] if task["dataset"] == name]
        details.update(
            working_objective_delta=new["datasets"][name] - old["datasets"][name],
            **{
                field: sum(task[field] for task in tasks)
                for field in (
                    "wins",
                    "ties",
                    "losses",
                    "baseline_only",
                    "candidate_only",
                    "neither",
                )
            },
        )
    bounds = _objective_bounds(roster, baseline, candidate)
    quality = paired["overall"]["benchmark_task_group_macro_delta"]
    lower = bounds["benchmark_task_group_macro"][0]
    robust_delta = robust(new) - robust(old)
    usage_fields = ("settled_usd_or_teacher_ceiling", "total_tokens")
    resources = {key: _growth(baseline_reader[key], reader[key]) for key in usage_fields}
    gates = {
        "native_macro_at_least_base": quality is not None and quality >= -_EPSILON,
        "missing_outcomes_cannot_reverse_macro": lower >= -_EPSILON,
        "robust_objective_at_least_base": robust_delta >= -_EPSILON,
        "missing_outcomes_cannot_reverse_robustness": bounds["robust_objective"][0] >= -_EPSILON,
        "no_family_drops_over_5pp": all(
            (delta := paired["datasets"][family]["task_group_macro_delta"]) is not None
            and delta >= -FAMILY_DROP_LIMIT - _EPSILON
            and values[0] >= -FAMILY_DROP_LIMIT - _EPSILON
            for family, values in bounds["datasets"].items()
        ),
        "reader_ledger_complete": all(
            _complete_reader(item, len(roster)) for item in (baseline_reader, reader)
        ),
        "reader_spend_growth_at_most_10pct": (
            resources[usage_fields[0]] is not None
            and resources[usage_fields[0]] <= READER_GROWTH_LIMIT + _EPSILON
        ),
        "reader_token_growth_at_most_10pct": (
            resources[usage_fields[1]] is not None
            and resources[usage_fields[1]] <= READER_GROWTH_LIMIT + _EPSILON
        ),
    }
    return {
        **paired,
        "robust_objective": {
            "baseline": robust(old),
            "candidate": robust(new),
            "delta": robust_delta,
        },
        "objective_missing_bounds": bounds,
        "leave_one_group_out": _leave_one_group_out(roster, baseline, candidate),
        "reader_growth": resources,
        "gates": gates,
        "passes_comparison": all(gates.values()),
    }


def _read_if_present(directory, name, default):
    path = directory / name
    return _read(path) if path.is_file() else default


def _json_rows(directory, name):
    path = directory / name
    if not path.is_file():
        return
    # At an interim snapshot the producer may be appending another line.
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    if lines and not content.endswith("\n"):
        lines.pop()
    yield from map(json.loads, lines)


def _configuration_key(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _arm_registry(directory, manifest):
    arms_by_phase = defaultdict(dict)
    all_arms = {}
    for row in _json_rows(directory, "candidate-starts.jsonl"):
        arm, policy = row["arm"], row["configuration"]
        prefix, phase, _ = arm.split(".")
        if prefix != "outcome" or phase not in manifest["rosters"] or arm in all_arms:
            raise ValueError(f"Unexpected or duplicated outcome arm {arm}")
        config = _configuration_key(policy)
        if config in arms_by_phase[phase]:
            raise ValueError(f"Duplicated evaluation of the same policy in {phase}")
        candidate = {
            "instructions": manifest["reader_instructions"][policy["reader"]],
            "program": manifest["rank_policies"][policy["retrieval"]],
        }
        signature = hashlib.sha256(_configuration_key(candidate).encode()).hexdigest()
        if signature != row["candidate"]:
            raise ValueError(f"Candidate digest disagrees with the frozen policy for {arm}")
        arms_by_phase[phase][config] = arm
        all_arms[arm] = row
    return all_arms, arms_by_phase


def _trial_registry(directory, all_arms, rosters):
    grades = defaultdict(dict)
    seen_rosters = {name: set(roster) for name, roster in rosters.items()}
    for row in _json_rows(directory, "trials.jsonl"):
        arm = row["arm"]
        phase = arm.split(".")[1]
        key = TaskKey(*(row[field] for field in ("dataset", "task", "group", "example")))
        if (
            row["candidate"] != all_arms[arm]["candidate"]
            or key not in seen_rosters[phase]
            or key in grades[arm]
        ):
            raise ValueError(f"Repeated, unregistered or out-of-panel receipt for {arm}")
        grades[arm][key] = row
    return grades


def _phase_views(directory):
    discovery = _read_if_present(directory, "discovery-results.json", {})
    vm = _read_if_present(directory, "validation-manifest.json", {})
    validation = _read_if_present(directory, "validation-results.json", {})
    cm = _read_if_present(directory, "confirmation-manifest.json", {})
    return {
        "discovery": {
            name: discovery[name]["winner"]
            for name in ("random", "gepa", "ada")
            if name in discovery
        },
        "validation": vm.get("frozen_discovery_finalists", {})
        | {
            name: report["configuration"]
            for name, report in validation.get("ablations", {}).items()
        },
        "confirmation": cm.get("frozen_arms", {}),
    }, validation.get("selection")


def _scoped_usage(rows, arms):
    grouped = defaultdict(list)
    unknown = Counter()
    for row in rows:
        stage, _, arm = row["stage"].partition(".")
        part, _, arm = arm.partition(".")
        if stage != "joint" or part not in ("answer", "grade"):
            unknown[_stage(row)] += 1
            continue
        if arm not in arms or arms[arm]["candidate"] != row["candidate_hash"]:
            raise ValueError(f"Ledger request disagrees with candidate start for {arm}")
        grouped[arm, _stage(row)].append(row)
    return grouped, unknown


def _per_arm(all_arms, grades, rosters, grouped):
    policies = {}
    for arm, row in all_arms.items():
        phase = arm.split(".")[1]
        expected = {(key.dataset, key.example) for key in rosters[phase]}
        candidate_grades = grades[arm]
        requests = {}
        for stage in ("reader", "grader"):
            rows = grouped[arm, stage]
            observed = {_question(receipt["case_id"]) for receipt in rows}
            if observed - expected:
                raise ValueError(f"Out-of-roster ledger requests in {arm}/{stage}")
            requests[stage] = _usage(rows)
        values = objective(rosters[phase], candidate_grades)
        policies[arm] = {
            **row,
            "recorded_grades": len(candidate_grades),
            "usable_grades": len(rosters[phase]) - values["missing"],
            "usable_grades_bounds": [
                len(rosters[phase]) - values["missing"],
                len(rosters[phase]),
            ],
            "grade_statuses": dict(
                Counter(
                    candidate_grades.get(key, {}).get("status", "unrecorded")
                    for key in rosters[phase]
                )
            ),
            "objective": values,
            "robust_objective": robustness(values),
            "reader_end_to_end_ms": {
                f"p{p}": _percentile((row["ask_ms"] for row in candidate_grades.values()), p)
                for p in (50, 95)
            },
            "resources": requests,
        }
    return policies


def robustness(report):
    return 0.8 * report["fitness"] + 0.2 * report["worst_dataset"]


def guard_frozen_rank_policies(report_directory: Path):
    """Replay frozen rank policies against eligible snapshots with update and delete."""
    from .multitask_data import ContextUnit, MemorySample
    from .scaled_rank import BYTE_BUDGET, RankCache, packet

    live = report_directory / "live"
    manifest = _read_if_present(live, "outcomes-manifest.json", None)
    confirmation = _read_if_present(live, "confirmation-manifest.json", None)
    if manifest is not None and confirmation is not None:
        aliases = {arm: config["retrieval"] for arm, config in confirmation["frozen_arms"].items()}
        policies = {alias: manifest["rank_policies"][alias] for alias in set(aliases.values())}
        roster = "confirmation configurations"
    else:
        retrieval = _read_if_present(report_directory / "retrieval", "summary.json", None)
        if retrieval is None:
            return None
        canonical = {}
        policies, aliases = {}, {}
        for name, policy in retrieval["nominees"].items():
            key = _configuration_key(policy)
            alias = canonical.setdefault(key, name)
            aliases[name] = alias
            policies[alias] = policy
        roster = "retrieval nominees"
    source = tuple(
        ContextUnit(
            f"history-{i}",
            f"Routine record number {i}: lunch meeting",
            session_id=f"session-{i // 4}",
        )
        for i in range(1800)
    )
    sentinel = ContextUnit(
        "eligible-verified",
        "zxqvarg mnjptok marsupial café",
        datetime(2025, 1, 1),
        "eligible-target",
    )
    outside = (
        ContextUnit("tenant-sentinel", sentinel.text, session_id="other-tenant"),
        ContextUnit("future-sentinel", sentinel.text, datetime(2026, 1, 1), "future-session"),
    )
    raw = (*source, sentinel, *outside)
    excluded = {unit.id for unit in outside}
    initial = MemorySample(
        "synthetic",
        "scope",
        "initial",
        "fixture",
        "dev",
        "zxqvarg mnjptok",
        tuple(unit for unit in raw if unit.id not in excluded),
    )
    changed = replace(
        initial,
        id="updated",
        units=(
            *source,
            replace(
                sentinel,
                text="zxqvarg mnjptok updated café",
            ),
        ),
    )
    deleted = replace(initial, id="deleted", units=source)
    snapshots = (initial, changed, deleted)
    tick = perf_counter()
    cache = RankCache(snapshots)
    cache_ms = (perf_counter() - tick) * 1000
    results = {}
    for name, policy in sorted(policies.items()):
        cached = [cache.packet(case, policy) for case in snapshots]
        uncached = [packet(case, policy) for case in snapshots]
        elapsed = []
        for _ in range(12):
            for case in snapshots:
                tick = perf_counter()
                cache.packet(case, policy)
                elapsed.append((perf_counter() - tick) * 1000)
        checks = {
            "cached_and_live_match": cached == uncached,
            "full_history_tail_retrieved": sentinel.id in cached[0].ids,
            "preexcluded_units_never_returned": all(
                not excluded.intersection(result.ids) for result in cached
            ),
            "update_returned_in_refreshed_snapshot": (
                "updated café" in cached[1].text and "marsupial café" not in cached[1].text
            ),
            "deleted_unit_absent_in_refreshed_snapshot": sentinel.id not in cached[2].ids,
            "utf8_budget_and_accounting": all(
                result.bytes_used == len(result.text.encode("utf-8")) <= BYTE_BUDGET
                for result in cached
            ),
        }
        results[name] = {
            "checks": checks,
            "pass": all(checks.values()),
            "warm_cache_lookups": len(elapsed),
            "p50_ms": _percentile(elapsed, 50),
            "p95_ms": _percentile(elapsed, 95),
        }
    return {
        "scope": "Synthetic snapshots are already eligibility-filtered. The replay exercises "
        "packet scope and update/delete by cache refresh. It provides no evidence about the "
        "application's tenant enforcement or production storage behavior.",
        "distinct_rank_policies": len(results),
        "policy_roster": roster,
        "snapshot_units": [len(case.units) for case in snapshots],
        "shared_cache_build_ms": cache_ms,
        "rank_aliases": aliases,
        "policies": results,
    }


def replay(directory: Path, ledger: Path):
    live = directory / "live"
    usage = _meter_rows(ledger)
    counter = _question_audit(usage)
    total = defaultdict(list)
    teacher_stages = defaultdict(list)
    for row in usage:
        total[row["run"], _split(row), _stage(row)].append(row)
        if _stage(row) == "teacher":
            teacher_stages[row["stage"]].append(row)
    retrieval = _read_if_present(directory / "retrieval", "summary.json", {})
    panel_stats = _read_if_present(directory, "audit.json", {})
    frozen_panels = _read_if_present(directory, "panels.json", {})
    frozen_questions = {
        (row["dataset"], row["example"])
        for phase, rows in frozen_panels.items()
        if phase != "proxy"
        for row in rows
    }
    tagged_questions = {
        question for row in usage if (question := _question(row["case_id"])) is not None
    }
    out_of_panel = tagged_questions - frozen_questions if frozen_panels else set()
    counter["tagged_outside_frozen_panels"] = len(out_of_panel)
    counter["pass"] &= not out_of_panel
    report = {
        "status": "incomplete",
        "retrieval": retrieval,
        "campaign_question_audit": counter,
        "frozen_panel_sizes": {phase: len(rows) for phase, rows in frozen_panels.items()},
        "frozen_live_unique_questions": len(frozen_questions),
        "historical_audit_scope": panel_stats.get("scope"),
        "historical_audit_checks": panel_stats.get("checks"),
        "teacher_usage_by_stage": {
            stage: _usage(rows) for stage, rows in sorted(teacher_stages.items())
        },
        "usage_by_run_split_stage": [
            {"run": run, "split": split, "stage": stage, **_usage(rows)}
            for (run, split, stage), rows in sorted(total.items())
        ],
    }
    manifest = _read_if_present(live, "outcomes-manifest.json", None)
    if manifest is None:
        return report
    arms, arms_by_phase = _arm_registry(live, manifest)
    rosters = {
        phase: tuple(TaskKey(**row) for row in items)
        for phase, items in manifest["rosters"].items()
    }
    if frozen_panels and any(
        manifest["rosters"][phase] != frozen_panels[phase] for phase in rosters
    ):
        raise ValueError("Live manifests disagree with the frozen campaign panels")
    grades = _trial_registry(live, arms, rosters)
    resources, unknown = _scoped_usage([row for row in usage if row["run"] == RUNS[1]], arms)
    policies = _per_arm(arms, grades, rosters, resources)
    views, selection = _phase_views(live)
    phases = {}
    for phase, roster in rosters.items():
        base = {"retrieval": manifest["rank_aliases"]["base"], "reader": "seed"}
        base_arm = arms_by_phase[phase].get(_configuration_key(base))
        aliases = {
            name: arms_by_phase[phase].get(_configuration_key(configuration))
            for name, configuration in ({"base": base} | views[phase]).items()
        }
        unique = {arm: info for arm, info in policies.items() if arm.split(".")[1] == phase}
        comparisons = {}
        if base_arm is not None:
            for arm in unique:
                if arm == base_arm:
                    continue
                comparison = _compare(
                    roster,
                    grades[base_arm],
                    grades[arm],
                    policies[base_arm]["resources"]["reader"],
                    policies[arm]["resources"]["reader"],
                    robustness,
                )
                comparison["passes_comparison"] &= counter["pass"]
                comparisons[arm] = comparison
        phases[phase] = {
            "planned_questions": len(roster),
            "planned_groups": len({(key.dataset, key.group) for key in roster}),
            "alias_to_shared_arm": aliases,
            "unique_arms": unique,
            "paired_against_baseline": comparisons,
        }
    result = _read_if_present(live, "outcomes-result.json", None)
    declared = phases["confirmation"]["alias_to_shared_arm"]
    final = phases["confirmation"]["unique_arms"]
    complete = bool(result) and all(
        arm and final[arm]["recorded_grades"] == len(rosters["confirmation"])
        for arm in declared.values()
    )
    if result and not complete:
        raise ValueError("Final aggregate exists without all frozen confirmation receipts")
    if complete:
        if result["confirmation_unique_arms"] != len(final):
            raise ValueError("Confirmation arm count disagrees with the final aggregate")
        for alias, arm in declared.items():
            recorded = result["confirmation"][alias]
            native = final[arm]["objective"]
            if (
                arm != recorded["arm"]
                or recorded["macro_fitness"] != native["fitness"]
                or recorded["datasets"] != native["datasets"]
                or recorded["missing"] != native["missing"]
            ):
                raise ValueError(f"Final aggregate disagrees with receipt replay for {alias}")
    report.update(
        status="complete" if complete else "incomplete",
        grade_policy=(
            "Native matches use paired scorable outcomes. A missing value scores zero for the "
            "working objective, and [0, 1] for its identification bounds."
        ),
        live_rank_aliases=manifest["rank_aliases"],
        live_unmapped_requests=dict(unknown),
        phases=phases,
        validation_selection=selection,
    )
    return report


def _number(value, decimals=2):
    return "—" if value is None else f"{value:.{decimals}f}"


def _pp(value):
    return _number(None if value is None else 100 * value)


def render_summary(report):
    audit = report["campaign_question_audit"]
    lines = [
        "# Scaled retrieval and outcome campaign",
        "",
        f"Receipt status is **{report['status']}**. "
        f"Ledger scope covers {audit['unique_dispatched']} distinct dispatched questions "
        f"against the {audit['limit']}-question limit. "
        f"{audit['unique_positive_charge']} questions have at least one positive receipt charge. "
        f"{audit['unique_with_ambiguous_pending']} questions have a pending reservation.",
        "",
    ]
    retrieval = report["retrieval"]
    if retrieval:
        lines.extend(
            [
                "## Annotated retrieval proxy",
                "",
                f"{retrieval['training_rows']} training questions and "
                f"{retrieval['unique_effective_policies_scored']} distinct effective policies. "
                "These scores measure retrieval evidence before the reader answers.",
                "",
                "| Nominee | Ranker | Packing | Depth | Robust proxy utility |",
                "|---|---|---|---:|---:|",
            ]
        )
        for name, policy in retrieval["nominees"].items():
            score = retrieval["objective"][name]["fitness"]
            depth = policy["depth"] or "full"
            lines.append(
                f"| {name} | {policy['ranker']} | {policy['pack']} | {depth} | {_pp(score)}% |"
            )
        lines.append("")
        lines.extend(
            [
                "| Search method | "
                + " | ".join(f"Seed {seed}" for seed in retrieval["seeds"])
                + " |",
                "|---|" + "---:|" * len(retrieval["seeds"]),
            ]
        )
        for name in ("random", "gepa", "ada"):
            scores = [
                f"{_pp(retrieval['runs'][f'{name}-{seed}']['fitness'])}%"
                for seed in retrieval["seeds"]
            ]
            lines.append(f"| {name} | " + " | ".join(scores) + " |")
        lines.append("")
    if "phases" not in report:
        return "\n".join(lines)
    for phase in ("validation", "confirmation"):
        details = report["phases"][phase]
        rows = details["unique_arms"]
        aliases = details["alias_to_shared_arm"]
        comparisons = details["paired_against_baseline"]
        lines.extend(
            [
                f"## {phase.title()}",
                "",
                f"{details['planned_questions']} planned questions across "
                f"{details['planned_groups']} source groups.",
                "",
                "| Candidate aliases | Usable grades | Native macro Δ (pp) | Robust Δ (pp) | "
                "W / T / L | Reader tokens | Reader spend (USD) | Reader p50 / p95 (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, info in rows.items():
            names = ", ".join(alias for alias, target in aliases.items() if target == arm) or arm
            comp = comparisons.get(arm)
            counts = (
                [sum(task[key] for task in comp["tasks"]) for key in ("wins", "ties", "losses")]
                if comp
                else []
            )
            reader = info["resources"]["reader"]
            lines.append(
                f"| {names} | {info['usable_grades']}/{details['planned_questions']} | "
                f"{_pp(comp['overall']['benchmark_task_group_macro_delta'] if comp else None)} | "
                f"{_pp(comp['robust_objective']['delta'] if comp else None)} | "
                f"{' / '.join(map(str, counts)) if counts else '—'} | "
                f"{reader['total_tokens']:,} | "
                f"{_number(reader['settled_usd_or_teacher_ceiling'], 6)} | "
                f"{_number(reader['p50_ms'], 0)} / {_number(reader['p95_ms'], 0)} |"
            )
        lines.append("")
        if waiting := [alias for alias, arm in aliases.items() if arm is None]:
            lines.extend(["Awaiting receipts for " + ", ".join(waiting) + ".", ""])
    selection = report.get("validation_selection")
    if selection:
        confirmation = report["phases"]["confirmation"]
        picked = selection["selected"]
        target = confirmation["alias_to_shared_arm"].get(picked)
        decision = confirmation["paired_against_baseline"].get(target)
        if picked == "base":
            text = "Validation retained the baseline."
        elif report["status"] != "complete":
            text = f"Validation selected {picked}. The confirmation audit is pending."
        else:
            failed = [name for name, passed in decision["gates"].items() if not passed]
            text = f"Validation selected {picked}. "
            if decision["passes_comparison"]:
                text += "The selected configuration passed the confirmation gates."
            elif failed:
                text += (
                    "Confirmation missed "
                    + ", ".join(gate.replace("_", " ") for gate in failed)
                    + "."
                )
            else:
                text += "The campaign exceeded the question audit limits."
        lines.extend(["## Validation selection", "", text, ""])
    confirmation = report["phases"]["confirmation"]
    if confirmation["paired_against_baseline"]:
        lines.extend(
            [
                "## Paired confirmation results by benchmark",
                "",
                "| Candidate aliases | Benchmark | Paired grades | Paired groups | Δ (pp) | "
                "W / T / L | Missing pairs |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, comp in confirmation["paired_against_baseline"].items():
            names = (
                ", ".join(
                    alias
                    for alias, target in confirmation["alias_to_shared_arm"].items()
                    if target == arm
                )
                or arm
            )
            for benchmark, summary in comp["datasets"].items():
                wtl = " / ".join(str(summary[key]) for key in ("wins", "ties", "losses"))
                lines.append(
                    f"| {names} | {benchmark} | {summary['paired']}/{summary['planned']} | "
                    f"{summary['paired_groups']}/{summary['planned_groups']} | "
                    f"{_pp(summary['task_group_macro_delta'])} | {wtl} | "
                    f"{summary['planned'] - summary['paired']} |"
                )
        lines.append("")
    lines.extend(
        [
            "The JSON report contains the per-task contrasts, missing-outcome bounds, source-group "
            "sensitivity, and separate reader, grader and teacher usage.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "ledger", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--offline-guard", action="store_true")
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    report = replay(args.directory, args.ledger)
    if args.offline_guard:
        report["offline_rank_guard"] = guard_frozen_rank_policies(args.directory)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.markdown:
        args.markdown.write_text(render_summary(report), encoding="utf-8")


if __name__ == "__main__":
    main()
