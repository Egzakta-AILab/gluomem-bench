"""Matched downstream utility for general memory research. Every roster item counts."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import fmean


@dataclass(frozen=True)
class TaskKey:
    dataset: str
    task: str
    group: str
    example: str


def objective(roster: tuple[TaskKey, ...], grades: dict[TaskKey, dict]) -> dict:
    """Macro-average history, native task and dataset in that order.

    A missing/failed answer earns zero on the working objective, with its own
    status counter. Unsupported grading invalidates that cell for promotion.
    Eligibility/privacy and serving budgets are separate release constraints.
    """
    expected = set(roster)
    if not roster or len(expected) != len(roster) or grades.keys() - expected:
        raise ValueError("Expected a nonempty unique roster and matching grade keys")
    cells = defaultdict(list)
    for key in roster:
        grade = grades.get(key, {})
        cells[key.dataset, key.task].append((key, grade))
    by_dataset = defaultdict(list)
    strata = []
    all_scores = []
    for (dataset, task), rows in sorted(cells.items()):
        groups = defaultdict(list)
        protocols = set()
        missing = 0
        for key, grade in rows:
            value = grade.get("value")
            if value is None:
                missing += 1
                value = 0.0
            else:
                if not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("The objective requires a normalized native task utility")
                protocols.add(grade["protocol"])
            groups[key.group].append(value)
            all_scores.append(value)
        if len(protocols) > 1:
            raise ValueError(f"Grading protocol drift in {dataset}/{task}")
        utility = fmean(fmean(values) for values in groups.values())
        strata.append(
            dict(
                dataset=dataset,
                task=task,
                fitness=utility,
                count=len(rows),
                groups=len(groups),
                missing=missing,
                failures={
                    "ungraded": missing,
                    "empty_packet": sum(g.get("bytes") == 0 for _, g in rows),
                    "incomplete_annotated_evidence": sum(
                        g.get("gold_support_complete") is False for _, g in rows
                    ),
                    "failed_with_all_annotated_evidence": sum(
                        g.get("gold_support_complete") is True and bool(g.get("value") == 0)
                        for _, g in rows
                    ),
                },
            )
        )
        by_dataset[dataset].append(utility)
    dataset_scores = {dataset: fmean(values) for dataset, values in by_dataset.items()}
    return {
        "fitness": fmean(dataset_scores.values()),
        "datasets": dataset_scores,
        "pooled_question_mean": fmean(all_scores),
        "worst_dataset": min(dataset_scores.values()),
        "strata": strata,
        "missing": sum(row["missing"] for row in strata),
    }
