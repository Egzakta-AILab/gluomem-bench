"""One query-time evidence budget choice optimized on seven task families."""

import hashlib
import itertools
import random
from collections import Counter

from . import campaign, scaled_ada, scaled_gepa, turn_efficiency
from .chrono_reader import read_json, sha
from .multitask_objective import TaskKey, objective
from .scale_transfer_data import OUT as TRANSFER
from .scale_transfer_data import PRIVATE
from .turn_policy_trial import frozen
from .unified_search import ABSTENTION_TASKS

OUT = TRANSFER.parent / "joint"
SPACE = {
    "signal": ["query_terms", "query_bytes", "coverage", "small_bytes", "small_lines"],
    "cutoff": [15, 30, 45, 60, 75, 90],
    "sense": ["low", "high"],
    "sufficiency": ["always", "coverage50", "coverage80", "brief", "full", "fragmented"],
}
BASE = dict(signal="query_terms", cutoff=30, sense="low", sufficiency="coverage50")
SEEDS = (31, 89, 187)
SAFETY = ("unsafe_fills", "false_abstentions", "stale_or_withdrawn_output")


def preregister():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen(
        OUT / "design.json",
        dict(
            policies=SPACE,
            seeds=list(SEEDS),
            attempts=24,
            budget_options=[2048, 4096],
            baseline="always 4096",
            objectives=(
                "Equal-family native task utility. Target 10% fewer reader tokens, <=1pp macro "
                "loss, <=4pp worst family or abstention-task loss, no added recorded unsafe "
                "fills, stale outputs, false abstentions, or missing grades."
            ),
            search=(
                "On discovery only, GEPA/AdaEvolve/random 24 seeds-and-mutations per run. Send "
                "the six highest-fitness distinct training choices (sorted settings tie break) "
                "and each search winner to validation. Pick highest saving eligible; if none, "
                "retain large and measure highest validation fitness challenger."
            ),
            split=(
                "Prior five-family fixed discovery/validation/confirmation. For each new "
                "family, sort development groups by salted hash then use every third for "
                "validation, remaining for training. All other groups are confirmation. "
                "No family/task/grade features in serving."
            ),
        ),
    )


def small(policy, features):
    """Choose the 2 KiB lane only when the signal and sufficiency gate pass."""
    if policy is None:
        return False
    if policy == "all":
        return True
    signal = features[policy["signal"]]
    cutoff = policy["cutoff"]
    signal_passes = signal < cutoff if policy["sense"] == "low" else signal >= cutoff
    if not signal_passes:
        return False
    return {
        "always": True,
        "coverage50": features["coverage"] >= 50,
        "coverage80": features["coverage"] >= 80,
        "brief": features["query_terms"] <= 48,
        "full": features["small_bytes"] >= 85,
        "fragmented": features["small_lines"] >= 30,
    }[policy["sufficiency"]]


def load_phase(phase):
    plans = read_json(turn_efficiency.OUT / phase / "plan.json")
    grades, fees = turn_efficiency.grades_and_fees(phase)
    result = []
    for p in plans:
        lanes = {}
        for k, v in p["lanes"].items():
            sig = v["request"]
            g = grades[sig]
            rs = [
                r
                for r in fees[hashlib.sha256(sig.encode()).hexdigest()]
                if r["stage"] == "turn.answer"
            ]
            if not rs:
                raise ValueError("Missing archived hosting receipt")
            lanes[int(k)] = dict(
                value=g["value"],
                protocol=g.get("protocol") or "ungraded",
                tokens=sum((r["prompt"] or 0) + (r["completion"] or 0) for r in rs),
                micros=sum(r["actual"] or 0 for r in rs),
                **{s: g.get("diagnostics", {}).get(s, 0) for s in SAFETY},
            )
        result.append((TaskKey(**p["case"]), p["signals"], lanes))
    for family in ("persona", "meetings"):
        a = read_json(TRANSFER / family / "answers.json")
        inputs = {r["id"]: r for r in read_json(PRIVATE / (family + ".json"))}
        dev = sorted(
            {r["group"] for r in inputs.values() if r["phase"] == "development"},
            key=lambda k: sha(["joint-budget-devsplit", family, k]),
        )
        val = set(dev[::3])
        by = {(r["id"], r["arm"]): r for r in a}
        for ident, r in inputs.items():
            split = (
                "confirmation"
                if r["phase"] == "held"
                else "validation"
                if r["group"] in val
                else "discovery"
            )
            if split != phase:
                continue
            lanes = {}
            for size, arm in ((2048, "compact"), (4096, "semantic")):
                row = by[ident, arm]
                v = row["value"]
                if v is not None and family == "meetings":
                    v /= 4
                lanes[size] = dict(
                    value=v, protocol=family, tokens=row["tokens"], micros=row["micros"]
                )
            result.append(
                (
                    TaskKey(family, r["task"], r["group"], ident),
                    turn_efficiency.signals(r["query"], r["packets"]["compact"]),
                    lanes,
                )
            )
    return result


def measure(pop, policy):
    table = {}
    tokens = cost = sw = 0
    errors = Counter()
    for key, feature, lanes in pop:
        choose = small(policy, feature)
        item = lanes[2048 if choose else 4096]
        table[key] = item
        sw += choose
        tokens += item["tokens"]
        cost += item["micros"]
        for field in SAFETY:
            errors[field] += item.get(field, 0)
    stats = objective(tuple(table), table)
    return {
        **stats,
        "tokens": tokens,
        "micros": cost,
        "short": sw,
        "safety": dict(errors),
        "n": len(table),
    }


def comparison(candidate, baseline):
    """Score a candidate and apply the preregistered promotion boundaries."""
    savings = 1 - candidate["tokens"] / baseline["tokens"]
    delta = candidate["fitness"] - baseline["fitness"]
    loss = max(baseline["datasets"][key] - value for key, value in candidate["datasets"].items())

    def abstention_strata(result):
        return {
            (row["dataset"], row["task"]): row["fitness"]
            for row in result["strata"]
            if row["task"].lower() in ABSTENTION_TASKS
        }

    baseline_abstention = abstention_strata(baseline)
    ab_loss = max(
        (baseline_abstention[key] - value for key, value in abstention_strata(candidate).items()),
        default=0,
    )
    new_errors = sum(
        max(0, candidate["safety"][key] - baseline["safety"][key]) for key in SAFETY
    ) + max(0, candidate["missing"] - baseline["missing"])
    gates = dict(
        tokens=10 * candidate["tokens"] <= 9 * baseline["tokens"],
        macro=delta >= -0.0100001,
        family=loss <= 0.0400001,
        abstention=ab_loss <= 0.0400001,
        no_new_errors=new_errors == 0,
    )
    penalty = (
        3 * max(0, -delta - 0.01)
        + 2 * max(0, loss - 0.04)
        + 2 * max(0, ab_loss - 0.04)
        + 0.075 * new_errors
    )
    score = max(0, min(1, 0.55 + 0.4 * min(savings, 0.40) + delta - penalty))
    return dict(
        fitness=score,
        savings=savings,
        delta=delta,
        worst_loss=loss,
        abstention_loss=ab_loss,
        gates=gates,
    )


def run():
    preregister()
    train = load_phase("discovery")
    val = load_phase("validation")
    ctrl = measure(train, None)
    cache = {}
    winners = []

    def evaluate(policy):
        tag = sha(policy)
        if tag not in cache:
            r = measure(train, policy)
            d = comparison(r, ctrl)
            cache[tag] = dict(policy=policy, score=d, objective=r)
        v = cache[tag]
        return {"fitness": v["score"]["fitness"], "strata": v["objective"]["strata"]}

    universe = [dict(zip(SPACE, s, strict=True)) for s in itertools.product(*SPACE.values())]
    for seed in SEEDS:
        for label, engine in (("gepa", scaled_gepa), ("ada", scaled_ada)):
            res = engine.search(BASE, SPACE, evaluate, attempts=24, seed=seed)
            winners.append(res["winner"])
            campaign.write_json(OUT / f"{label}-{seed}.json", res)
        subset = [BASE, *random.Random(seed).sample([x for x in universe if x != BASE], 23)]
        winners.append(max(subset, key=lambda p: evaluate(p)["fitness"]))
    ranked = sorted(
        cache.values(), key=lambda v: (-v["score"]["fitness"], sorted(v["policy"].items()))
    )
    nominees = {sha(p): p for p in [*winners, *(r["policy"] for r in ranked[:6])]}
    vb = measure(val, None)
    validation = {k: comparison(measure(val, p), vb) for k, p in nominees.items()}
    eligible = [k for k in validation if all(validation[k]["gates"].values())]
    best = (
        max(eligible, key=lambda k: validation[k]["savings"])
        if eligible
        else max(validation, key=lambda k: validation[k]["fitness"])
    )
    chosen = nominees[best]
    frozen(
        OUT / "selection.json",
        dict(
            promoted=bool(eligible),
            challenger=chosen,
            training_evaluations=len(cache),
            validation=validation,
            nominees=nominees,
        ),
    )
    final = load_phase("confirmation")
    if {k for k, _, _ in final} & {k for k, _, _ in [*train, *val]}:
        raise ValueError("Duplicate final cases")
    all_results = {}
    for label, pop in (("discovery", train), ("validation", val), ("confirmation", final)):
        base = measure(pop, None)
        all_results[label] = {}
        for arm, settings in (("large", None), ("compact", "all"), ("candidate", chosen)):
            r = measure(pop, settings)
            all_results[label][arm] = dict(score=r, comparison=comparison(r, base))
    campaign.write_json(OUT / "results.json", all_results)
    print(
        "search",
        len(cache),
        "qualified",
        bool(eligible),
        "confirmation",
        all_results["confirmation"]["candidate"]["comparison"],
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("run", "freeze"))
    parser.add_argument("--output", type=Path, default=OUT, help="Directory for this replay")
    args = parser.parse_args()
    OUT = args.output.resolve()
    (preregister if args.stage == "freeze" else run)()
