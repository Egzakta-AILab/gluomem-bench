"""Run matched GEPA, AdaEvolve, and random search, followed by frozen local transfer."""

import argparse
import itertools
import json
import random
from collections import Counter, defaultdict, deque
from hashlib import sha256
from statistics import fmean
from time import perf_counter

from . import campaign, scaled_ada, scaled_gepa
from .multitask_live import key
from .scale_retrieval import BASE, SPACE, content_words, prepare_history
from .scale_retrieval_panels import OUT, describe, load, order
from .unified_search import ABSTENTION_TASKS

ATTEMPTS = 16
SEEDS = (42, 187)
LIMIT = 3072


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8-sig"))


def write(name, value):
    campaign.write_json(OUT / name, value)


def stamp(policy):
    return json.dumps(policy, sort_keys=True)


def load_panels():
    data, _ = load()
    lookup = {(c.dataset, c.task, c.group, c.id): c for c in data}
    manifest = read("roster.json")
    return {
        name: tuple(lookup[r["dataset"], r["task"], r["group"], r["example"]] for r in rows)
        for name, rows in manifest["panels"].items()
    }


def discovery_split(cases):
    groups = defaultdict(set)
    for c in cases:
        groups[c.dataset].add(c.group)
    validation = {
        (family, group)
        for family, pool in groups.items()
        for group in sorted(pool, key=lambda g: order("development-validation", family, g))[
            : max(1, len(pool) // 5)
        ]
    }
    dev, buckets = [], defaultdict(list)
    for c in cases:
        if (c.dataset, c.group) in validation:
            dev.append(c)
        else:
            buckets[(c.dataset, c.task)].append(c)
    queues = [
        deque(sorted(bucket, key=lambda c: order("discovery", c.dataset, c.task, c.id)))
        for _, bucket in sorted(buckets.items())
    ]
    selected = []
    while queues and len(selected) < LIMIT:
        for queue in queues:
            selected.append(queue.popleft())
            if len(selected) == LIMIT:
                break
        queues = [queue for queue in queues if queue]
    return tuple(selected), tuple(dev)


def per_history(cases):
    by_history = defaultdict(list)
    for c in cases:
        by_history[id(c.units)].append(c)
    return list(by_history.values())


def prepare(cases):
    for group in per_history(cases):
        by_query = defaultdict(list)
        for c in group:
            by_query[c.query].append(c)
        for query, item in prepare_history(group):
            for c in by_query[query]:
                yield c, item


def witness(c):
    if c.task in ABSTENTION_TASKS or c.id.endswith("_abs"):
        return None
    query = content_words(c.query)
    gold = content_words(c.gold or "") - query
    source = {unit.id: unit.text for unit in c.units if unit.id in c.support_ids}
    annotated = tuple(
        tuple(words) for text in source.values() if (words := content_words(text) - query)
    )
    if not gold and not annotated:
        return None
    return gold, annotated


def evaluate(packet, ref):
    gold, annotated = ref
    found = content_words(packet)
    answer = len(gold & found) / len(gold) if gold else None
    support = (
        fmean(len(found.intersection(words)) / len(words) for words in annotated)
        if annotated
        else None
    )
    score = fmean(x for x in (answer, support) if x is not None)
    return score, answer, support


def aggregate(rows):
    reports = []
    for (dataset, task), scores in sorted(rows.items()):
        n = len(scores)
        reports.append(
            {
                "dataset": dataset,
                "task": task,
                "n": n,
                "fitness": fmean(score for score, _, _ in scores),
                "miss_at_20": fmean(answer == 0 for _, answer, _ in scores),
                "packing_drops": fmean(support == 0 for _, _, support in scores),
            }
        )
    family = {
        dataset: fmean(r["fitness"] for r in reports if r["dataset"] == dataset)
        for dataset in sorted({row["dataset"] for row in reports})
    }
    return {"fitness": fmean(family.values()), "family": family, "strata": reports}


class Replay:
    def __init__(self, cases):
        self.items = []
        self.scores = {}
        histories = per_history(cases)
        started = perf_counter()
        for i, group in enumerate(histories, 1):
            valid = {key(c): ref for c in group if (ref := witness(c)) is not None}
            for c, item in prepare(c for c in group if key(c) in valid):
                self.items.append(((c.dataset, c.task), item, valid[key(c)]))
            if i % 25 == 0 or i == len(histories):
                print(
                    f"prepared {i}/{len(histories)} histories, {len(self.items)} rows "
                    f"in {perf_counter() - started:.1f}s",
                    flush=True,
                )

    def score(self, name):
        if name in self.scores:
            return self.scores[name]
        policy = json.loads(name) if name.startswith("{") else None
        results = defaultdict(list)
        for cell, item, ref in self.items:
            packet = item.packet(policy) if policy else item.controls[name]
            results[cell].append(evaluate(packet, ref))
        report = aggregate(results)
        self.scores[name] = report
        print(f"fitness {name} {report['fitness']:.6f}", flush=True)
        return report


def matched_random(score, *, attempts, seed):
    rng = random.Random(seed)
    configs = [
        dict(zip(SPACE, values, strict=True)) for values in itertools.product(*SPACE.values())
    ]
    configs.remove(BASE)
    policies = [BASE, *rng.sample(configs, attempts - 1)]
    trace = [{"policy": p, **score(p)} for p in policies]
    winner = max(trace, key=lambda row: row["fitness"])
    return {
        "method": "random",
        "seed": seed,
        "winner": winner["policy"],
        "winner_fitness": winner["fitness"],
        "evaluations": trace,
    }


def search():
    panels = load_panels()
    discovery, validation = discovery_split(panels["development"])
    write(
        "local-panels.json",
        {
            name: describe(cases)
            for name, cases in (
                ("discovery", discovery),
                ("development_validation", validation),
                ("transfer", panels["transfer"]),
                ("answer_confirmation", panels["confirmation"]),
            )
        },
    )
    replay = Replay(discovery)
    winners = {}
    for method, searcher in (
        ("gepa", scaled_gepa.search),
        ("adaevolve", scaled_ada.search),
        ("random", matched_random),
    ):
        for seed in SEEDS:
            if (OUT / f"{method}-{seed}.json").exists():
                outcome = read(f"{method}-{seed}.json")
            else:

                def score(policy):
                    return replay.score(stamp(policy))

                args = (score,) if method == "random" else (BASE, SPACE, score)
                outcome = searcher(*args, attempts=ATTEMPTS, seed=seed)
                write(f"{method}-{seed}.json", outcome)
            winners[method, seed] = outcome["winner"]
    del replay
    replay = Replay(validation)
    reports = {stamp(p): replay.score(stamp(p)) for p in winners.values()}
    controls = {name: replay.score(name) for name in ("char_density", "best_turns")}
    champion = max(reports, key=lambda p: (reports[p]["fitness"], p))
    strongest = max(controls, key=lambda name: controls[name]["fitness"])
    implementation = __import__(__package__ + ".scale_retrieval", fromlist=["__file__"])
    with open(implementation.__file__, "rb") as source:
        code_sha = sha256(source.read()).hexdigest()
    write(
        "freeze.json",
        {
            "candidate": json.loads(champion),
            "strongest": strongest,
            "implementation_sha256": code_sha,
            "control_scores": controls,
            "candidate_scores": reports,
            "winners": {f"{method}-{seed}": policy for (method, seed), policy in winners.items()},
            "selection_metric": "Equal family macro of task-macro extractive proxy scores",
            "reader": "fixed prior short reader",
        },
    )


def transfer():
    panels = load_panels()
    freeze = read("freeze.json")
    candidate = freeze["candidate"]
    results = defaultdict(lambda: defaultdict(list))
    count = Counter()
    cases = panels["transfer"]
    for i, group in enumerate(per_history(cases), 1):
        valid = {key(c): ref for c in group if (ref := witness(c)) is not None}
        for c, item in prepare(group):
            packets = item.controls | {"candidate": item.packet(candidate)}
            count["replayed"] += 1
            ref = valid.get(key(c))
            for name, packet in packets.items():
                if len(packet.encode()) > 4096:
                    raise ValueError("Evidence packet over budget")
                if ref is not None:
                    results[name][c.dataset, c.task].append(evaluate(packet, ref))
        print(f"transfer history {i}, {count['replayed']}/{len(cases)} cases", flush=True)
    write(
        "transfer.json",
        {
            "cases": len(cases),
            "replayed": count["replayed"],
            "scores": {name: aggregate(rows) for name, rows in results.items()},
            "selected_on": "development_validation",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["search", "transfer"])
    args = parser.parse_args()
    {"search": search, "transfer": transfer}[args.phase]()
