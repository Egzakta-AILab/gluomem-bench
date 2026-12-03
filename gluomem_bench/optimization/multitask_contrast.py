"""Descriptive matched contrasts for a frozen multi-benchmark answer roster."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
from statistics import fmean

from .multitask_objective import TaskKey, objective


def _mean(values):
    values = list(values)
    return fmean(values) if values else None


def _value(grade):
    value = grade.get("value")
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError("Matched native utility must be numeric and in [0, 1]")
    if value is not None and grade.get("status", "scored") != "scored":
        raise ValueError("Only scored native outcomes may carry a value")
    return None if value is None else float(value)


def _compare_cell(rows):
    counts = Counter(wins=0, ties=0, losses=0, baseline_only=0, candidate_only=0, neither=0)
    pairs = defaultdict(list)
    protocols = set()
    lower, upper = 0.0, 0.0
    for key, baseline, candidate in rows:
        left, right = _value(baseline), _value(candidate)
        for grade, value in ((baseline, left), (candidate, right)):
            if value is not None:
                protocols.add((grade["metric"], grade["protocol"]))
        lower += (right if right is not None else 0) - (left if left is not None else 1)
        upper += (right if right is not None else 1) - (left if left is not None else 0)
        if left is None or right is None:
            missing = (
                "baseline_only"
                if left is not None
                else "candidate_only"
                if right is not None
                else "neither"
            )
            counts[missing] += 1
            continue
        delta = right - left
        pairs[key.group].append(delta)
        counts["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
    if len(protocols) > 1:
        key = rows[0][0]
        raise ValueError(f"Incompatible native metric or protocol in {key.dataset}/{key.task}")
    metric, protocol = next(iter(protocols), (None, None))
    return {
        "metric": metric,
        "protocol": protocol,
        "planned": len(rows),
        "paired": sum(map(len, pairs.values())),
        **counts,
        "baseline_status": dict(Counter(g.get("status", "missing") for _, g, _ in rows)),
        "candidate_status": dict(Counter(g.get("status", "missing") for _, _, g in rows)),
        "planned_groups": len({key.group for key, _, _ in rows}),
        "paired_groups": len(pairs),
        "pooled_delta": _mean(value for values in pairs.values() for value in values),
        "group_macro_delta": _mean(fmean(values) for values in pairs.values()),
        "full_roster_pooled_delta_bounds": (
            [lower / len(rows), upper / len(rows)] if protocols else None
        ),
    }


def _resource_delta(pairs, field):
    left, right = [], []
    for baseline, candidate in pairs:
        values = [g.get(field) for g in (baseline, candidate)]
        if all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in values):
            left.append(values[0])
            right.append(values[1])
    return {
        "paired": len(left),
        "baseline_mean": _mean(left),
        "candidate_mean": _mean(right),
        "mean_delta": _mean(new - old for old, new in zip(left, right, strict=True)),
    }


def paired_report(
    roster: Sequence[TaskKey],
    baseline: Mapping[TaskKey, dict],
    candidate: Mapping[TaskKey, dict],
) -> dict:
    """Compare candidates on the same frozen roster and same native grading protocol.

    Native contrasts use complete pairs. Missing outcomes remain explicit coverage
    gaps. The operational objective is also reported with its failure convention.
    """
    keys = set(roster)
    if not roster or len(keys) != len(roster) or (baseline.keys() | candidate.keys()) - keys:
        raise ValueError("Expected a nonempty unique roster and only matching grade keys")
    grouped = defaultdict(list)
    for key in roster:
        grouped[key.dataset, key.task].append((key, baseline.get(key, {}), candidate.get(key, {})))
    tasks = [
        {"dataset": dataset, "task": task, **_compare_cell(rows)}
        for (dataset, task), rows in sorted(grouped.items())
    ]
    datasets = {}
    for dataset in sorted({key.dataset for key in roster}):
        planned = [key for key in roster if key.dataset == dataset]
        strata = [row for row in tasks if row["dataset"] == dataset]
        observed = [row for row in strata if row["paired"]]
        paired_groups = {
            key.group
            for key in planned
            if _value(baseline.get(key, {})) is not None
            and _value(candidate.get(key, {})) is not None
        }
        count = sum(row["paired"] for row in observed)
        datasets[dataset] = {
            "planned": len(planned),
            "paired": count,
            "planned_groups": len({key.group for key in planned}),
            "paired_groups": len(paired_groups),
            "planned_tasks": len(strata),
            "paired_tasks": len(observed),
            "pooled_normalized_delta": (
                sum(row["pooled_delta"] * row["paired"] for row in observed) / count
                if count
                else None
            ),
            "task_group_macro_delta": _mean(row["group_macro_delta"] for row in observed),
        }

    observed = {name: row for name, row in datasets.items() if row["paired"]}
    count = sum(row["paired"] for row in observed.values())
    bench_macro = _mean(row["task_group_macro_delta"] for row in observed.values())
    pooled = (
        sum(row["pooled_normalized_delta"] * row["paired"] for row in observed.values()) / count
        if count
        else None
    )
    old_objective = objective(tuple(roster), dict(baseline))
    new_objective = objective(tuple(roster), dict(candidate))
    measured_resources = [(baseline.get(key, {}), candidate.get(key, {})) for key in roster]
    return {
        "tasks": tasks,
        "datasets": datasets,
        "overall": {
            "planned": len(roster),
            "paired": count,
            "planned_datasets": len(datasets),
            "paired_datasets": len(observed),
            "pooled_normalized_delta": pooled,
            "benchmark_task_group_macro_delta": bench_macro,
            "working_objective_baseline": old_objective["fitness"],
            "working_objective_candidate": new_objective["fitness"],
            "working_objective_delta": new_objective["fitness"] - old_objective["fitness"],
        },
        "leave_one_benchmark_out": {
            "scope": "Descriptive sensitivity on the same scored predictions; no retraining",
            "benchmark_task_group_macro_delta": {
                excluded: _mean(
                    row["task_group_macro_delta"]
                    for name, row in observed.items()
                    if name != excluded
                )
                for excluded in datasets
            },
        },
        "resources": {
            field: _resource_delta(measured_resources, field)
            for field in ("bytes", "ask_ms", "judge_calls")
        },
        "uncertainty": {
            "population_interval": None,
            "interval_scope": (
                "Per-task pooled bounds vary missing utilities over [0, 1]. "
                "They are identification bounds, without a sampling confidence level."
            ),
            "limitation": (
                "Questions share histories, and histories within a benchmark may still share "
                "source material or generation procedures. Observed groups are not verified "
                "independent users. A one-group benchmark slice estimates no between-history "
                "variation. Public development panels do not support population or power claims."
            ),
            "single_group_datasets": [
                name for name, row in datasets.items() if row["paired_groups"] == 1
            ],
        },
    }
