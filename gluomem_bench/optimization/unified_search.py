"""Optimize one packet-fill router over measured outcomes from five memory task families."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from itertools import product
from math import ceil
from pathlib import Path
from statistics import fmean

from . import campaign, scaled_ada, scaled_gepa
from .multitask_objective import TaskKey, objective
from .scaled_campaign_report import (
    _arm_registry,
    _configuration_key,
    _meter_rows,
    _question,
    _stage,
    _trial_registry,
)
from .unified_search_actions import (
    ARCHIVE,
    BASE,
    CONFIGS,
    EVERYDAY,
    OUTPUT,
    ROOT,
    acquire,
    read,
    rows,
    sha,
)

SPACE = {
    "alternative": tuple(arm for arm in CONFIGS if arm != BASE),
    "switch": (
        "always",
        "low_128",
        "low_256",
        "low_512",
        "low_2048",
        "low_3968",
        "high_128",
        "high_256",
        "high_512",
        "high_2048",
        "high_3968",
    ),
}
SEED_POLICY = {"alternative": "char_seed", "switch": "high_2048"}
COST_LIMIT = 1.10
FLOOR = 0.05
ABSTENTION_TASKS = {"abstention", "adversarial", "cold_start", "missing", "withdrawal"}
DEFAULT_FRESH = ROOT / "autoresearch/decision-reader-261203/holdout-fresh"


def route(policy, baseline_bytes):
    """Run baseline retrieval to get packet fill, then choose one reader/retriever."""
    if policy is None:
        return BASE
    switch = policy["switch"]
    if switch == "always":
        return policy["alternative"]
    direction, _, threshold = switch.partition("_")
    below = baseline_bytes < int(threshold)
    return policy["alternative"] if below == (direction == "low") else BASE


def _key(row):
    return TaskKey(*(row[name] for name in ("dataset", "task", "group", "example")))


def public_manifest(archive=ARCHIVE):
    return read(archive / "outcomes-manifest.json")


def _public(phase, archive=ARCHIVE, public_run="dec03-scaled-outcomes-v1"):
    manifest = public_manifest(archive)
    rosters = {name: tuple(map(_key, rows)) for name, rows in manifest["rosters"].items()}
    starts, by_phase = _arm_registry(archive, manifest)
    trials = _trial_registry(archive, starts, rosters)
    receipts = defaultdict(list)
    for row in _meter_rows(campaign.DEFAULT_LEDGER, (public_run,)):
        if _stage(row) == "reader":
            dataset, ident = _question(row["case_id"])
            arm = row["stage"].removeprefix("joint.answer.")
            if starts[arm]["candidate"] != row["candidate_hash"]:
                raise ValueError("Archived reader did not use the registered configuration")
            receipts[arm, dataset, ident].append(row)
    result = defaultdict(dict)
    for arm, (rank, reader) in CONFIGS.items():
        archived = by_phase[phase][_configuration_key({"retrieval": rank, "reader": reader})]
        if trials[archived].keys() != set(rosters[phase]):
            raise ValueError("Public support for a frozen configuration is incomplete")
        for case, row in trials[archived].items():
            meter = receipts[archived, case.dataset, case.example]
            if (
                not meter
                or row["status"] == "scored"
                and not any(
                    r["served_model"] == manifest["model"] and r["actual"] is not None
                    for r in meter
                )
            ):
                raise ValueError("Public reader trial lacks matching metered calls")
            result[case][arm] = dict(row, **_receipt_totals(meter))
    return result


def _receipt_totals(meter):
    return {
        "actual_microusd": sum(row["actual"] or 0 for row in meter),
        "unsettled_holds_microusd": sum(row["held"] for row in meter if row["actual"] is None),
        "tokens": sum((row["prompt"] or 0) + (row["completion"] or 0) for row in meter),
        "calls": len(meter),
    }


def load_phase(
    phase, out, *, allowed=tuple(CONFIGS), archive=ARCHIVE, public_run="dec03-scaled-outcomes-v1"
):
    table = _public(phase, archive, public_run)
    planned = read(out / f"everyday-{phase}-plan.json")
    trace_name = planned.get("ledger_run", f"dec03-unified-everyday-{phase}-v3")
    receipts = defaultdict(list)
    for row in _meter_rows(campaign.DEFAULT_LEDGER, (trace_name,)):
        _, ident = _question(row["case_id"])
        arm = row["stage"].removeprefix("unified.answer.")
        receipts[ident, arm].append(row)
    for row in rows(out / f"everyday-{phase}.jsonl"):
        key, arm = _key(row), row["arm"]
        if arm in table[key] or arm not in CONFIGS:
            raise ValueError("Duplicate or unknown action configuration")
        meter = receipts[key.example, arm]
        if row["status"] == "scored" and not any(
            r["served_model"] == campaign.STUDENT and r["actual"] is not None for r in meter
        ):
            raise ValueError("Action grade has no matched metered call")
        table[key][arm] = dict(
            row, **_receipt_totals(meter), protocol=planned.get("protocol", "action-exact-json-v1")
        )
        if row["status"] != "scored":
            table[key][arm]["value"] = None
    everyday = {key: t for key, t in table.items() if key.dataset == EVERYDAY}
    if (
        len(everyday) != planned["cases"]
        or sum(map(len, everyday.values())) != planned["planned_requests"]
        or any(BASE not in t or not set(allowed) <= t.keys() for t in everyday.values())
    ):
        raise ValueError("Incomplete action trials")
    for table_row in table.values():
        baseline_bytes = table_row[BASE]["bytes"]
        for row in table_row.values():
            if row.get("baseline_bytes", baseline_bytes) != baseline_bytes:
                raise ValueError("Router signal differs across action arms")
            if not 0 <= row["bytes"] <= public_manifest_packet_limit():
                raise ValueError("Input receipt exceeds the fixed evidence budget")
    return table


def public_manifest_packet_limit():
    # All public and action input receipts have an identical 4 KiB cap.
    return 4096


def _details(table, policy, *, selector=None):
    selected = {
        key: row[route(policy, row[BASE]["bytes"]) if selector is None else selector(key, policy)]
        for key, row in table.items()
    }
    report = objective(tuple(selected), selected)
    report["macro"] = report["fitness"]
    report["robust"] = 0.8 * report["macro"] + 0.2 * report["worst_dataset"]
    report["serving"] = {}
    for family in report["datasets"]:
        chosen = [row for key, row in selected.items() if key.dataset == family]
        latency = sorted(row["ask_ms"] for row in chosen)
        report["serving"][family] = {
            name: sum(row[name] for row in chosen)
            for name in ("actual_microusd", "unsettled_holds_microusd", "tokens", "calls")
        } | {
            "prompts": len(chosen),
            "bytes_mean": fmean(row["bytes"] for row in chosen),
            "p50_ms": latency[ceil(0.50 * len(latency)) - 1],
            "p95_ms": latency[ceil(0.95 * len(latency)) - 1],
        }
    report["abstention_tasks"] = {
        f"{cell['dataset']}/{cell['task']}": cell["fitness"]
        for cell in report["strata"]
        if cell["task"].lower() in ABSTENTION_TASKS
    }
    report["action_safety"] = {
        field: sum(row[field] for key, row in selected.items() if key.dataset == EVERYDAY)
        for field in (
            "unknown_slots",
            "correct_unknowns",
            "unsafe_fills",
            "false_abstentions",
            "stale_or_withdrawn_output",
            "slots",
        )
    }
    report["source_groups"] = {
        family: len({key.group for key in selected if key.dataset == family})
        for family in report["datasets"]
    }
    report["switched"] = sum(row["arm"] != table[key][BASE]["arm"] for key, row in selected.items())
    return report, selected


def _comparison(table, policy, baseline, *, selector=None):
    report, selected = _details(table, policy, selector=selector)
    old, old_rows = baseline
    report["family_delta"] = {
        name: score - old["datasets"][name] for name, score in report["datasets"].items()
    }
    report["abstention_delta"] = {
        name: score - old["abstention_tasks"][name]
        for name, score in report["abstention_tasks"].items()
    }
    safety, before = report["action_safety"], old["action_safety"]
    slack = FLOOR * safety["slots"]

    def serving_total(item, name):
        return sum(row[name] for row in item["serving"].values())

    def bounds(lower):
        paired = {}
        for key, row in selected.items():
            prior = old_rows[key]
            value, base = row["value"], prior["value"]
            if row["arm"] == prior["arm"]:
                delta = 0
            else:
                delta = (lower if value is None else value) - (
                    (1 - lower) if base is None else base
                )
            paired[key] = {"value": (delta + 1) / 2, "protocol": "paired_delta"}
        result = objective(tuple(selected), paired)
        return 2 * result["fitness"] - 1

    gates = {
        "family_floor": min(report["family_delta"].values()) >= -FLOOR,
        "abstention_floor": all(delta >= -FLOOR for delta in report["abstention_delta"].values()),
        "action_errors": all(
            safety[field] <= before[field] + slack
            for field in ("unsafe_fills", "false_abstentions", "stale_or_withdrawn_output")
        ),
        "settled_reader_cost": serving_total(report, "actual_microusd")
        <= COST_LIMIT * serving_total(old, "actual_microusd"),
        "missing": report["missing"] <= old["missing"] + max(1, 0.02 * len(table)),
    }
    report["paired_macro_bounds"] = [bounds(0), bounds(1)]
    report["gates"] = gates
    report["fitness"] = report["robust"] if all(gates.values()) else 0.0
    return report


def _audit(*tables):
    seen_groups, seen_examples = set(), set()
    for table in tables:
        groups = {(key.dataset, key.group) for key in table}
        examples = {(key.dataset, key.example) for key in table}
        if seen_groups & groups or seen_examples & examples:
            raise ValueError("Cross-split history or question overlap")
        seen_groups.update(groups)
        seen_examples.update(examples)


def search(out, attempts, seeds, python, archive, public_run, fresh):
    kwargs = {"archive": archive, "public_run": public_run}
    tables = [load_phase(phase, out, **kwargs) for phase in ("discovery", "validation")]
    confirmation_roster = tuple(map(_key, public_manifest(archive)["rosters"]["confirmation"]))
    _audit(*tables, confirmation_roster)
    test_public_groups = {(key.dataset, key.group) for key in confirmation_roster}
    train_base, dev_base = map(lambda table: _details(table, None), tables)
    cache = {}

    def evaluate(policy):
        key = _configuration_key(policy)
        if key not in cache:
            cache[key] = _comparison(tables[0], policy, train_base)
        report = cache[key]
        # The existing GEPA and AdaEvolve adapters see aggregate task trajectories only.
        return {"fitness": report["fitness"], "strata": report["strata"]}

    results, nominees = {}, {"baseline": None}
    options = [dict(zip(SPACE, values, strict=True)) for values in product(*SPACE.values())]
    for seed in seeds:
        randomized = [
            SEED_POLICY,
            *random.Random(seed).sample(
                [policy for policy in options if policy != SEED_POLICY], attempts - 1
            ),
        ]
        random_trials = [{"candidate": policy, **evaluate(policy)} for policy in randomized]
        results[f"random_{seed}"] = {
            "winner": max(random_trials, key=lambda row: row["fitness"])["candidate"],
            "distinct_evaluations": len(random_trials),
            "training_candidates": random_trials,
        }
        results[f"gepa_{seed}"] = scaled_gepa.search(
            SEED_POLICY, SPACE, evaluate, attempts=attempts, seed=seed
        )
        results[f"ada_{seed}"] = scaled_ada.search(
            SEED_POLICY, SPACE, evaluate, attempts=attempts, seed=seed, python=python
        )
    nominees.update({arm: result["winner"] for arm, result in results.items()})
    development = {
        arm: _comparison(tables[1], policy, dev_base) for arm, policy in nominees.items()
    }
    baseline = development["baseline"]
    eligible = [
        arm
        for arm in nominees
        if development[arm]["fitness"] > baseline["fitness"]
        and development[arm]["paired_macro_bounds"][0] >= 0
    ]
    selected = max(eligible, key=lambda arm: development[arm]["fitness"], default="baseline")
    top = max(
        (arm for arm in nominees if arm != "baseline"), key=lambda arm: development[arm]["robust"]
    )
    notes = {
        "public_confirmation_groups": len(test_public_groups),
        "public_history_and_question_overlap": 0,
        "archive_confirmation_previously_evaluated_outside_this_search": True,
        "training_unique_router_programs": len(cache),
        "method_budget_including_shared_seed": attempts,
        "test_selected_using_development_only": True,
        "baseline": None,
        "space": SPACE,
        "seed_policy": SEED_POLICY,
        "cost_limit_multiplier": COST_LIMIT,
        "allowed_family_regression": FLOOR,
        "outcomes_manifest_sha256": sha(archive / "outcomes-manifest.json"),
        "independent_synthetic_confirmation_source_sha256": sha(fresh / "holdout.json"),
        "independent_synthetic_confirmation_gold_sha256": sha(fresh / "holdout-gold.json"),
    }
    campaign.write_json(
        out / "search-results.json",
        {
            **notes,
            "train": {
                "baseline": train_base[0],
                "nominees": {
                    arm: cache[_configuration_key(policy)]
                    for arm, policy in nominees.items()
                    if policy
                },
            },
            "development": development,
            "optimizers": results,
        },
    )
    campaign.write_json(
        out / "freeze.json",
        {
            **notes,
            "nominees": nominees,
            "selected": selected,
            "top_challenger": top,
        },
    )


def confirm(out, archive, public_run, fresh, *, collect=False):
    frozen = read(out / "freeze.json")
    if sha(archive / "outcomes-manifest.json") != frozen["outcomes_manifest_sha256"]:
        raise ValueError("Public configuration manifest changed after freeze")
    kwargs = {"archive": archive, "public_run": public_run}
    used = [frozen["nominees"][label] for label in frozen["nominees"]]
    if collect:
        source, gold = fresh / "holdout.json", fresh / "holdout-gold.json"
        if (
            sha(source) != frozen["independent_synthetic_confirmation_source_sha256"]
            or sha(gold) != frozen["independent_synthetic_confirmation_gold_sha256"]
        ):
            raise ValueError("Independent action test source or reference changed after freeze")
        acquire(
            "confirmation",
            source,
            gold,
            out,
            routed=lambda size: {route(policy, size) for policy in used},
            archive=archive,
        )
    tables = [load_phase(phase, out, **kwargs) for phase in ("discovery", "validation")]
    test = load_phase("confirmation", out, allowed=(BASE,), **kwargs)
    _audit(*tables, test)
    base = _details(test, None)
    candidates = {
        arm: _comparison(test, policy, base) for arm, policy in frozen["nominees"].items()
    }
    winner = candidates[frozen["selected"]]
    campaign.write_json(
        out / "confirmation.json",
        {
            "freeze_sha256": sha(out / "freeze.json"),
            "source_group_and_question_overlap": 0,
            "reports": candidates,
            "selected": frozen["selected"],
            "top_challenger": frozen["top_challenger"],
            "promote": bool(
                frozen["selected"] != "baseline"
                and all(winner["gates"].values())
                and winner["robust"] > base[0]["robust"]
                and winner["paired_macro_bounds"][0] > 0
            ),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("search", "collect-test", "confirm"))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--seed", type=int, nargs="+", default=(42, 187, 10943))
    parser.add_argument("--ada-python", type=Path, default=scaled_ada.DEFAULT_PYTHON)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--public-run", default="dec03-scaled-outcomes-v1")
    parser.add_argument("--fresh", type=Path, default=DEFAULT_FRESH)
    args = parser.parse_args()
    if args.phase == "search":
        search(
            args.out,
            args.attempts,
            args.seed,
            args.ada_python,
            args.archive,
            args.public_run,
            args.fresh,
        )
    else:
        confirm(
            args.out,
            args.archive,
            args.public_run,
            args.fresh,
            collect=args.phase == "collect-test",
        )


if __name__ == "__main__":
    main()
