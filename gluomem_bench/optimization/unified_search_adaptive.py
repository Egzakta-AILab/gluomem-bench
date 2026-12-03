"""Compare uncertainty and disagreement routers on existing measured memory outcomes."""

from __future__ import annotations

import argparse
import random
from itertools import product
from pathlib import Path

from . import campaign, scaled_ada, scaled_gepa, unified_search
from .unified_search_actions import BASE, OUTPUT, read, sha
from .unified_search_adaptive_features import generate, index_features
from .unified_search_sensitivity import _correct

OUT = OUTPUT / "adaptive"
ALT = "char_seed"
MAX_SWITCH_RATE = 0.60
SPACE = {
    "signal": ("disagreement", "coverage_gap", "word_uncertainty"),
    "direction": ("high", "low"),
    "cutoff": (10, 25, 50, 70, 85, 95),
    "extra_evidence_bytes": (0, 32, 128, 384, 4096),
    "alternative": (ALT,),
}
SEED = {
    "signal": "disagreement",
    "direction": "high",
    "cutoff": 50,
    "extra_evidence_bytes": 128,
    "alternative": ALT,
}


def route(policy, features):
    """Use neither corpus identity nor outcome data in serving decisions."""
    if policy is None:
        return BASE
    metric = features[policy["signal"]]
    below = metric < policy["cutoff"]
    extra = features["char_bytes"] - features["word_bytes"]
    if below == (policy["direction"] == "low") and extra <= policy["extra_evidence_bytes"]:
        return policy["alternative"]
    return BASE


def _table(phase, directory):
    outcomes = unified_search.load_phase(phase, OUTPUT, allowed=(BASE, ALT))
    signals = index_features(directory, phase)
    if outcomes.keys() != signals.keys():
        raise ValueError("Recomputed signals must cover the complete measured panel")
    for key, arms in outcomes.items():
        feature = signals[key]
        for arm, lane in ((BASE, "word"), (ALT, "char")):
            if arms[arm]["packet_sha256"] != feature[f"{lane}_sha256"]:
                raise ValueError(f"Recomputed retrieval disagrees with archived packet: {key}")
            if arms[arm]["bytes"] != feature["signals"][f"{lane}_bytes"]:
                raise ValueError("Recomputed retrieval disagrees with archived evidence bytes")
    sensitivity = read(OUTPUT / "score-v2-sensitivity/sensitivity.json")
    for change in sensitivity["receipt_audit"][phase]["provable_schema_key_corrections"]:
        key = next(
            key
            for key in outcomes
            if key.dataset == "everyday" and key.example == change["example"]
        )
        row = outcomes[key][change["arm"]]
        if not _correct(row, read(unified_search.DEFAULT_FRESH / "holdout-gold.json")[key.example]):
            raise ValueError("Archived V2 correction no longer matches measured receipt")
        row["stale_or_withdrawn_output"] = False
        row["value"] = 1.0
    return outcomes, signals


def _evaluate(table, features):
    baseline = unified_search._details(table, None)

    def evaluate(policy):
        report = unified_search._comparison(
            table,
            policy,
            baseline,
            selector=lambda key, active: route(active, features[key]["signals"]),
        )
        report["switch_rate"] = report["switched"] / len(table)
        report["gates"]["switch_ceiling"] = report["switch_rate"] <= MAX_SWITCH_RATE
        if not report["gates"]["switch_ceiling"]:
            report["fitness"] = 0.0
        return report

    return evaluate


def search(out, attempts, seeds, python):
    phases = ("discovery", "validation")
    if not all((out / f"{phase}-features.json").exists() for phase in phases):
        generate(phases, out)
    train, train_signals = _table("discovery", out)
    dev, dev_signals = _table("validation", out)
    unified_search._audit(
        train,
        dev,
        tuple(
            map(unified_search._key, unified_search.public_manifest()["rosters"]["confirmation"])
        ),
    )
    train_evaluate = _evaluate(train, train_signals)
    dev_evaluate = _evaluate(dev, dev_signals)
    cache, distinct_routes = {}, set()
    options = [dict(zip(SPACE, values, strict=True)) for values in product(*SPACE.values())]

    def evaluate(policy):
        signature = unified_search._configuration_key(policy)
        if signature not in cache:
            cache[signature] = train_evaluate(policy)
            distinct_routes.add(
                tuple(route(policy, row["signals"]) for row in train_signals.values())
            )
        report = cache[signature]
        # GEPA selects on aggregate task trajectories and the measured weakest cells.
        return {"fitness": report["fitness"], "strata": report["strata"]}

    trajectories = {}
    for seed in seeds:
        random_policies = [
            SEED,
            *random.Random(seed).sample(
                [policy for policy in options if policy != SEED], attempts - 1
            ),
        ]
        random_scores = [{"candidate": policy, **evaluate(policy)} for policy in random_policies]
        trajectories[f"random_{seed}"] = {
            "winner": max(random_scores, key=lambda trial: trial["fitness"])["candidate"],
            "winner_fitness": max(row["fitness"] for row in random_scores),
            "candidate_count": len(random_scores),
            "evaluations": random_scores,
        }
        trajectories[f"gepa_{seed}"] = scaled_gepa.search(
            SEED, SPACE, evaluate, attempts=attempts, seed=seed
        )
        trajectories[f"ada_{seed}"] = scaled_ada.search(
            SEED, SPACE, evaluate, attempts=attempts, seed=seed, python=python
        )
    nominees = {"baseline": None} | {
        name: result["winner"] for name, result in trajectories.items()
    }
    development = {name: dev_evaluate(policy) for name, policy in nominees.items()}
    baseline = development["baseline"]
    qualified = [
        name
        for name, report in development.items()
        if report["fitness"] > baseline["fitness"] and report["paired_macro_bounds"][0] >= 0
    ]
    selected = max(qualified, key=lambda name: development[name]["fitness"], default="baseline")
    top = max(trajectories, key=lambda name: development[name]["robust"])
    campaign.write_json(
        out / "search-results.json",
        {
            "optimizer_logs": trajectories,
            "train_reports": {name: train_evaluate(policy) for name, policy in nominees.items()},
            "development_reports": development,
            "unique_programs": len(cache),
            "possible_programs": len(options),
            "unique_training_dispatch_vectors": len(distinct_routes),
            "program_budget_per_method_seed": attempts,
        },
    )
    campaign.write_json(
        out / "freeze.json",
        {
            "selected": selected,
            "top_unconstrained": top,
            "nominees": nominees,
            "space": SPACE,
            "switch_ceiling": MAX_SWITCH_RATE,
            "seed": SEED,
            "seeds": seeds,
            "public_archive_manifest": sha(unified_search.ARCHIVE / "outcomes-manifest.json"),
            "training_features": sha(out / "discovery-features.json"),
            "validation_features": sha(out / "validation-features.json"),
            "protocol": sha(out / "protocol.md"),
        },
    )


def confirm(out):
    frozen = read(out / "freeze.json")
    if not (out / "confirmation-features.json").exists():
        generate(("confirmation",), out)
    table, signals = _table("confirmation", out)
    unified_search._audit(
        index_features(out, "discovery"), index_features(out, "validation"), table
    )
    evaluate = _evaluate(table, signals)
    reports = {name: evaluate(policy) for name, policy in frozen["nominees"].items()}
    selected, top = frozen["selected"], frozen["top_unconstrained"]
    candidate, base = reports[selected], reports["baseline"]
    promote = (
        selected != "baseline"
        and all(candidate["gates"].values())
        and candidate["robust"] > base["robust"]
        and candidate["paired_macro_bounds"][0] > 0
    )
    campaign.write_json(
        out / "confirmation.json",
        {
            "freeze_sha256": sha(out / "freeze.json"),
            "confirmation_features": sha(out / "confirmation-features.json"),
            "no_case_or_source_group_overlap": True,
            "previously_seen_public_confirmation": True,
            "selected": selected,
            "top_unconstrained": top,
            "passes_exploratory_gate": promote,
            "reports": reports,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("search", "confirm"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--attempts", type=int, default=24)
    parser.add_argument("--seed", type=int, nargs="+", default=(42, 187, 10943))
    parser.add_argument("--ada-python", type=Path, default=scaled_ada.DEFAULT_PYTHON)
    args = parser.parse_args()
    if args.phase == "search":
        search(args.out, args.attempts, args.seed, args.ada_python)
    else:
        confirm(args.out)
