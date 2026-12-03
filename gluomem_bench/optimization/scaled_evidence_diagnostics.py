"""Relate frozen confirmation outcomes to annotated evidence retained in each packet."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from .campaign import write_json
from .multitask_controls import has_annotated_support
from .multitask_live import key
from .multitask_objective import TaskKey
from .scaled_panels import build_panels


def summarize(pairs):
    usable = [(first, second) for first, second in pairs if None not in (first, second)]
    return {
        "questions": len(pairs),
        "paired_grades": len(usable),
        "base_mean": fmean(a for a, _ in usable) if usable else None,
        "candidate_mean": fmean(b for _, b in usable) if usable else None,
        "wins": sum(b > a for a, b in usable),
        "ties": sum(b == a for a, b in usable),
        "losses": sum(b < a for a, b in usable),
    }


def history_sensitivity(baseline, candidate, draws=5000):
    """Apply identical positive weights to a history across its tasks and both arms."""
    rng = np.random.default_rng(42)
    by_family = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for case, old in baseline.items():
        new = candidate[case]
        by_family[case.dataset][case.task][case.group].append(
            ((old["value"] or 0.0), (new["value"] or 0.0))
        )
    families = {}
    for family, tasks in sorted(by_family.items()):
        groups = sorted({group for row in tasks.values() for group in row})
        weights = dict(zip(groups, rng.exponential(size=(len(groups), draws)), strict=True))
        task_draws = []
        for group_rows in tasks.values():
            w = np.stack([weights[group] for group in group_rows], axis=1)
            means = np.array([np.mean(rows, axis=0) for rows in group_rows.values()])
            task_draws.append((w @ means) / w.sum(axis=1, keepdims=True))
        families[family] = np.mean(task_draws, axis=0)
    values = np.stack(tuple(families.values()))
    macro = values.mean(axis=0)
    robust = 0.8 * macro + 0.2 * values.min(axis=0)

    def interval(arr):
        delta = arr[:, 1] - arr[:, 0]
        return {"p2_5": float(np.quantile(delta, 0.025)), "p97_5": float(np.quantile(delta, 0.975))}

    return {
        "method": "Paired Bayesian bootstrap on observed history groups inside each family. "
        "Shared weights across tasks, equal tasks and families, missing outcomes zero. "
        "Describes sensitivity to represented histories. Unseen tasks, people and judge "
        "stochasticity are outside these conditional intervals.",
        "seed": 42,
        "draws": draws,
        "macro_delta": interval(macro),
        "robust_delta": interval(robust),
        "family_deltas": {family: interval(arr) for family, arr in families.items()},
    }


def diagnose(cases, directory):
    final = json.loads((directory / "outcomes-result.json").read_text(encoding="utf-8"))
    policies = {name: row["arm"] for name, row in final["confirmation"].items()}
    tracked = set(policies.values())
    grades = defaultdict(dict)
    for line in (directory / "trials.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["arm"] in tracked:
            identity = TaskKey(**{field: r[field] for field in TaskKey.__dataclass_fields__})
            if identity in grades[r["arm"]]:
                raise ValueError("Repeated question in frozen confirmation arm")
            grades[r["arm"]][identity] = r
    roster = set(map(key, cases))
    if any(set(grades[arm]) != roster for arm in tracked):
        raise ValueError("Incomplete frozen confirmation panel")
    baseline = grades[policies["base"]]
    results = {}
    for arm in sorted(tracked):
        groups = defaultdict(lambda: defaultdict(list))
        for case in cases:
            if not has_annotated_support(case):
                continue
            a, b = baseline[key(case)], grades[arm][key(case)]
            labels = [
                "complete" if row["gold_support_complete"] else "incomplete" for row in (a, b)
            ]
            if any(row["gold_support_complete"] is None for row in (a, b)):
                raise ValueError("Incomplete support annotations in receipt")
            for family in ("all_annotated", case.dataset):
                groups[family]["_to_".join(labels)].append((a["value"], b["value"]))
        results[arm] = {
            family: {label: summarize(rows) for label, rows in sorted(bins.items())}
            for family, bins in sorted(groups.items())
        }
    return {
        "aliases": policies,
        "selected": final["selection"]["selected"],
        "scope": "Descriptive paired question means on answerable turn-annotated cases. "
        "Complete means every labeled turn is present. Differences may also reflect reader "
        "instructions, redundant sources, task difficulty, or grader variation.",
        "support_transitions": results,
        "history_weight_sensitivity": {
            arm: history_sensitivity(baseline, grades[arm]) for arm in sorted(tracked)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    bench = Path(__file__).resolve().parents[2]
    _, _, _, cases, _ = build_panels(args.data_dir, bench)
    write_json(args.campaign / "evidence-diagnostics.json", diagnose(cases, args.campaign / "live"))


if __name__ == "__main__":
    main()
