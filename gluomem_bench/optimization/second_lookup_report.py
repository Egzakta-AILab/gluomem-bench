"""Report the frozen paired second-lookup experiment from local receipts."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
from math import ceil
from pathlib import Path

from .multitask_contrast import paired_report
from .multitask_objective import TaskKey, objective

ARM_BYTE_LIMITS = {"two": 2048, "three": 3072, "four": 4096, "lookup": 3072}
FRESH_RUN = "dec03-second-lookup-fresh-v1"


def _read_trials(path, roster):
    arms = {arm: {} for arm in ARM_BYTE_LIMITS}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = TaskKey(*(row[field] for field in ("dataset", "task", "group", "example")))
            if row["arm"] not in arms or key not in roster or key in arms[row["arm"]]:
                raise ValueError(f"Unexpected or repeated trial for {row['arm']}/{key}")
            arms[row["arm"]][key] = row
    for arm, rows in arms.items():
        if set(rows) != roster:
            raise ValueError(f"Incomplete frozen panel for {arm}: {len(rows)}/{len(roster)} trials")
    return arms


def _read_usage(path, run):
    stages = defaultdict(list)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for stage, case, candidate, prompt, completion, actual, accounting in db.execute(
            """SELECT stage, case_id, candidate_hash, prompt, completion, actual, accounting
               FROM optimization_usage JOIN calls USING(id) WHERE run=?""",
            (run,),
        ):
            if any(value is None for value in (prompt, completion, actual)):
                raise ValueError(f"Unsettled or incomplete request receipt for {stage}/{case}")
            stages[stage].append((case, candidate, prompt, completion, actual, accounting))
    return stages


def _resources(usage):
    micros = sum(row[4] for row in usage)
    return {
        "requests": len(usage),
        "input_tokens": sum(row[2] for row in usage),
        "output_tokens": sum(row[3] for row in usage),
        "usd_micros": micros,
        "usd": micros / 1_000_000,
        "accounting": dict(Counter(row[5] for row in usage)),
    }


def _arm_usage(arm, rows, stages):
    answers, grades = (stages.pop(f"joint.{stage}.{arm}", []) for stage in ("answer", "grade"))
    trial_calls = {
        (f"{row['split']}/{key.dataset}/{key.example}", row["candidate"]): row["judge_calls"]
        for key, row in rows.items()
    }
    actual_answers = Counter(row[:2] for row in answers)
    if len(trial_calls) != len(rows) or actual_answers != Counter(trial_calls.keys()):
        raise ValueError(f"Answer ledger does not match frozen trials for {arm}")
    if Counter(row[:2] for row in grades) != Counter(trial_calls):
        raise ValueError(f"Grading ledger does not match frozen trials for {arm}")
    latency = sorted(row["ask_ms"] for row in rows.values())
    return {
        "answer": _resources(answers),
        "grading": _resources(grades),
        "total": _resources(answers + grades),
        "ask_latency": {f"p{p}_ms": latency[ceil(len(latency) * p / 100) - 1] for p in (50, 95)},
    }


def _resource_deltas(before, after):
    difference = {
        stage: {
            field: after[stage][field] - before[stage][field]
            for field in ("requests", "input_tokens", "output_tokens", "usd_micros")
        }
        for stage in ("answer", "grading", "total")
    }
    for stage in difference.values():
        stage["usd"] = stage["usd_micros"] / 1_000_000
    difference["ask_latency"] = {
        field: after["ask_latency"][field] - before["ask_latency"][field]
        for field in before["ask_latency"]
    }
    return difference


def _support(rows):
    annotated = [row for row in rows if row.get("gold_support_complete") is not None]
    complete = [row for row in annotated if row["gold_support_complete"]]
    return {
        "annotated": len(annotated),
        "all_support": len(complete),
        "failed_with_all_support": sum(row["value"] == 0 for row in complete),
        "ungraded_with_all_support": sum(row["value"] is None for row in complete),
        "positive_utility_with_all_support": sum((row["value"] or 0) > 0 for row in complete),
    }


def _evidence(pairs):
    changed = sum(left["packet_sha256"] != right["packet_sha256"] for left, right in pairs)
    left_annotated = [left for left, _ in pairs if left.get("gold_support_complete") is not None]
    recovered, lost, failures_recovered = 0, 0, 0
    for left, right in pairs:
        before, after = left.get("gold_support_complete"), right.get("gold_support_complete")
        if (before is None) != (after is None):
            raise ValueError("Support annotation availability differs across paired trial receipts")
        recovered += before is False and after is True
        lost += before is True and after is False
        failures_recovered += (
            before is True and after is True and left["value"] == 0 and (right["value"] or 0) > 0
        )
    return {
        "packet_pairs": len(pairs),
        "changed_packet": changed,
        "changed_packet_fraction": changed / len(pairs),
        "annotated_pairs": len(left_annotated),
        "recovered_all_support": recovered,
        "lost_all_support": lost,
        "recovered_zero_scores_with_all_support_in_both_arms": failures_recovered,
    }


def _advancement(arms):
    lookup = arms["lookup"]
    four = arms["four"]
    quality_deltas = {
        arm: lookup["quality"]["fitness"] - result["quality"]["fitness"]
        for arm, result in arms.items()
        if arm != "lookup"
    }
    dataset_deltas = {
        dataset: score - four["quality"]["datasets"][dataset]
        for dataset, score in lookup["quality"]["datasets"].items()
    }
    lookup_answer, four_answer = (value["usage"]["answer"] for value in (lookup, four))
    lookup_tokens, four_tokens = (
        usage["input_tokens"] + usage["output_tokens"] for usage in (lookup_answer, four_answer)
    )
    checks = {
        "fitness_at_least_all_controls": all(delta >= 0 for delta in quality_deltas.values()),
        "each_dataset_within_five_points_of_four": all(
            delta >= -0.05 - 1e-12 for delta in dataset_deltas.values()
        ),
        "at_least_ten_percent_fewer_reader_tokens_than_four": (
            four_tokens > 0 and 10 * lookup_tokens <= 9 * four_tokens
        ),
        "lower_reader_cost_than_four": lookup_answer["usd_micros"] < four_answer["usd_micros"],
    }
    return {
        "passes": all(checks.values()),
        "checks": checks,
        "fitness_deltas": quality_deltas,
        "dataset_deltas_vs_four": dataset_deltas,
        "reader_token_totals": {"lookup": lookup_tokens, "four": four_tokens},
    }


def _fresh_evidence_diagnostic(roster, baseline, lookup):
    def buckets():
        return {
            name: Counter(gains=0, losses=0, ties=0, unpaired=0)
            for name in (
                "identical_packets_all_rows",
                "annotated_non_abstention",
                "identical_packets_annotated_non_abstention",
                "recovered_complete_support",
            )
        }

    overall = buckets()
    by_dataset = {dataset: buckets() for dataset in sorted({key.dataset for key in roster})}
    for key in roster:
        left, right = baseline[key], lookup[key]
        before = left.get("gold_support_complete")
        after = right.get("gold_support_complete")
        same_packet = left["packet_sha256"] == right["packet_sha256"]
        old_score, new_score = left["value"], right["value"]
        if old_score is None or new_score is None:
            outcome = "unpaired"
        elif new_score > old_score:
            outcome = "gains"
        elif new_score < old_score:
            outcome = "losses"
        else:
            outcome = "ties"

        strata = []
        if same_packet:
            strata.append("identical_packets_all_rows")
        if before is not None and after is not None and "abst" not in key.task.casefold():
            strata.append("annotated_non_abstention")
            if same_packet:
                strata.append("identical_packets_annotated_non_abstention")
            if not before and after:
                strata.append("recovered_complete_support")
        for stratum in strata:
            overall[stratum][outcome] += 1
            by_dataset[key.dataset][stratum][outcome] += 1
    return {"overall": overall, "by_dataset": by_dataset}


def replay(directory: Path, ledger: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    roster = tuple(TaskKey(**row) for row in manifest["panel"])
    if not roster or len(roster) != len(set(roster)):
        raise ValueError("Expected a nonempty panel of unique task keys")
    grades = _read_trials(directory / "trials.jsonl", set(roster))
    usage = _read_usage(ledger, manifest["run"])
    arms = {
        arm: {
            "byte_limit": ARM_BYTE_LIMITS[arm],
            "quality": objective(roster, rows),
            "coverage": dict(Counter(row["status"] for row in rows.values())),
            "evidence": _support(rows.values()),
            "usage": _arm_usage(arm, rows, usage),
        }
        for arm, rows in grades.items()
    }
    if usage:
        raise ValueError(f"Unexpected ledger stages for {manifest['run']}: {sorted(usage)}")
    live_result = directory / "result.json"
    if live_result.exists():
        reported = json.loads(live_result.read_text(encoding="utf-8"))
        if reported != {arm: summary["quality"] for arm, summary in arms.items()}:
            raise ValueError("Live aggregate disagrees with replayed trial grades")
    comparisons = {}
    for baseline, candidate in combinations(arms, 2):
        old, new = grades[baseline], grades[candidate]
        comparisons[f"{candidate}_vs_{baseline}"] = {
            "baseline": baseline,
            "candidate": candidate,
            "quality": paired_report(roster, old, new),
            "evidence": _evidence([(old[key], new[key]) for key in roster]),
            "usage_delta": _resource_deltas(arms[baseline]["usage"], arms[candidate]["usage"]),
        }
    result = {
        "run": manifest["run"],
        "panel_n": len(roster),
        "original_control": "lookup_vs_two",
        "same_budget_control": "lookup_vs_three",
        "advancement": _advancement(arms) if manifest["run"] == FRESH_RUN else None,
        "arms": arms,
        "comparisons": comparisons,
    }
    if manifest["run"] == FRESH_RUN:
        result["fresh_evidence_diagnostic"] = _fresh_evidence_diagnostic(
            roster, grades["two"], grades["lookup"]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("directory", "ledger", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    report = replay(args.directory, args.ledger)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
