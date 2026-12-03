"""Learn packet choice from native answer changes and test transfer to entire unseen tasks."""

import json
import re
from collections import Counter, defaultdict
from itertools import product
from statistics import fmean

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from . import campaign
from . import compact_transfer as transfer
from .chrono_reader import read_json, sha
from .compact_encoder import OUT as ENCODER
from .compact_encoder import PRIVATE
from .multitask_live import SEED, key, messages
from .turn_policy_trial import frozen

OUT = ENCODER.parent / "joint-answers"
CONFIGS = list(product((1, 2, 3), (8, 24, 48), (-0.03, 0, 0.025, 0.06)))
ARMS = ("large", "small", "alternative")


def tokens(s):
    return re.findall(r"[^\W_]+", s.casefold())


def features(query, left, right):
    q = set(tokens(query))
    a, b = Counter(tokens(left)), Counter(tokens(right))
    sa, sb = set(a), set(b)
    return [
        len(q),
        len(query.encode()),
        len(left.splitlines()),
        len(right.splitlines()),
        len(sa) / max(1, a.total()),
        len(sb) / max(1, b.total()),
        len(q & sa) / max(1, len(q)),
        len(q & sb) / max(1, len(q)),
        len(sa & sb) / max(1, len(sa | sb)),
        (a & b).total() / max(1, (a | b).total()),
        len(left.encode()) / 2048,
        len(right.encode()) / 2048,
    ]


def data():
    grades = read_json(transfer.OUT / "scores.json")
    index = {(a, r["dataset"], r["example"]): r for a, entries in grades.items() for r in entries}
    winner = read_json(transfer.OUT / "freeze.json")["candidate"]
    result = []
    for c, item in transfer.prepare(transfer.prior.load_panels()["confirmation"]):
        packets = (item.prior_char, item.char, item.packet(winner))
        arms = []
        for name, packet in zip(("char_4k_archive", "char_2k", "composed"), packets, strict=True):
            row = index[name, c.dataset, c.id]
            from dataclasses import asdict

            if sha([asdict(key(c)), messages(c, SEED.instructions, packet)]) != row["request"]:
                raise ValueError("Packet does not match scored request")
            arms.append((row["value"], row["reader_tokens"], row["reader_cost"]))
        result.append(
            dict(
                id=c.id,
                domain=c.dataset,
                task=c.task,
                group=c.group,
                x=features(c.query, packets[1], packets[2]),
                arms=arms,
            )
        )
    for domain in ("meetings", "persona", "fresh"):
        index = {(r["id"], r["arm"]): r for r in read_json(ENCODER / domain / "answers.json")}
        for r in read_json(PRIVATE / (domain + ".json")):
            factor = 1 if domain == "persona" else 4
            arms = []
            for a in ("mini4", "mini2", "mix2"):
                g = index[r["id"], a]
                arms.append(
                    (None if g["value"] is None else g["value"] / factor, g["tokens"], g["micros"])
                )
            result.append(
                dict(
                    id=r["id"],
                    domain=domain,
                    task=r["task"],
                    group=r["group"],
                    x=features(r["query"], r["packets"]["mini2"], r["packets"]["mix2"]),
                    arms=arms,
                )
            )
    return result


def weights(rows):
    by_task = defaultdict(set)
    by_family = defaultdict(set)
    counts = Counter()
    for r in rows:
        f, t, g = r["domain"], r["task"], r["group"]
        by_family[f].add(t)
        by_task[f, t].add(g)
        counts[f, t, g] += 1
    return np.array(
        [
            1
            / (
                len(by_family[r["domain"]])
                * len(by_task[r["domain"], r["task"]])
                * counts[r["domain"], r["task"], r["group"]]
            )
            for r in rows
        ]
    )


def train(train_rows, target_rows, depth, leaf):
    y = np.array(
        [[(a[0] or 0) - (r["arms"][0][0] or 0) for a in r["arms"][1:]] for r in train_rows]
    )
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=709)
    tree.fit([r["x"] for r in train_rows], y, sample_weight=weights(train_rows))
    return tree.predict([r["x"] for r in target_rows])


def choices(predicted, cutoff):
    return np.where(predicted.max(axis=1) >= cutoff, predicted.argmax(axis=1) + 1, 0)


def metric(rows, selection):
    selected = [r["arms"][int(i)] for r, i in zip(rows, selection, strict=True)]
    base = [r["arms"][0] for r in rows]
    w = weights(rows)
    return dict(
        n=len(rows),
        groups=len({r["group"] for r in rows}),
        quality=float(np.average([a[0] or 0 for a in selected], weights=w)),
        delta=float(
            np.average(
                [(a[0] or 0) - (b[0] or 0) for a, b in zip(selected, base, strict=True)], weights=w
            )
        ),
        tokens=sum(a[1] for a in selected),
        base_tokens=sum(a[1] for a in base),
        savings=1 - sum(a[1] for a in selected) / sum(a[1] for a in base),
        micros=sum(a[2] for a in selected),
        routes={a: int(sum(int(i) == j for i in selection)) for j, a in enumerate(ARMS)},
        missing=sum(a[0] is None for a in selected),
        baseline_missing=sum(a[0] is None for a in base),
    )


def aggregate(scores):
    return dict(
        delta=fmean(v["delta"] for v in scores),
        worst=min(v["delta"] for v in scores),
        savings=1 - sum(v["tokens"] for v in scores) / sum(v["base_tokens"] for v in scores),
        missing=sum(max(0, v["missing"] - v["baseline_missing"]) for v in scores),
    )


def feasible(score):
    return (
        score["delta"] >= -0.01
        and score["worst"] >= -0.04
        and score["missing"] == 0
        and score["savings"] >= 0.1
    )


def challenger_utility(score):
    return (
        score["delta"]
        + 0.25 * score["savings"]
        + 3 * min(0, score["worst"] + 0.04)
        - 0.05 * score["missing"]
    )


def run():
    frozen(
        OUT / "design.json",
        dict(
            configs=[list(c) for c in CONFIGS],
            seed=709,
            selection="Completely hold one family out. On the remaining five, use inner "
            "leave-one-family-out answer-level utility differences to fit/evaluate trees. "
            "Choose the highest token savings with >=10% savings, <=1pp macro loss, "
            "<=4pp worst family loss, zero increases in missing by family. If none "
            "qualify serve the full packet; also score the nearest challenger diagnostically.",
            available="Twelve cheap features of the user query and the two small evidence packets. "
            "No dataset/task name, group, proxy or reference at serving time.",
            safety=(
                "This routing test covers read-only QA. Actions and their "
                "authorization are separate."
            ),
            fresh=(
                "Apply the held-meetings model to the 39 queries on 35 separate meetings as well."
            ),
            scope="Six previously measured families. The policy class and "
            "splits are frozen before joint "
            "search. Earlier arm-level aggregate scores are known; this "
            "is archive cross-validation.",
        ),
    )
    rows = data()
    families = sorted({r["domain"] for r in rows} - {"fresh"})
    by = {f: [r for r in rows if r["domain"] == f] for f in [*families, "fresh"]}
    output = {}
    for target in families:
        donors = [f for f in families if f != target]
        train_rows = [r for f in donors for r in by[f]]
        inner = defaultdict(list)
        for v in donors:
            fit = [r for r in train_rows if r["domain"] != v]
            for depth, leaf in sorted({c[:2] for c in CONFIGS}):
                values = train(fit, by[v], depth, leaf)
                for conf in (c for c in CONFIGS if c[:2] == (depth, leaf)):
                    inner[conf].append(metric(by[v], choices(values, conf[2])))
        scored = {c: aggregate(v) for c, v in inner.items()}
        eligible = [c for c, v in scored.items() if feasible(v)]

        best = (
            max(eligible, key=lambda c: (scored[c]["savings"], challenger_utility(scored[c])))
            if eligible
            else max(scored, key=lambda c: challenger_utility(scored[c]))
        )
        for f in [target, "fresh"] if target == "meetings" else [target]:
            test = by[f]
            selected = choices(train(train_rows, test, *best[:2]), best[2])
            output[f] = dict(
                donor_families=donors,
                train_cases=len(train_rows),
                inner_eligible=len(eligible),
                best=list(best),
                inner=scored[best],
                candidate=metric(test, selected),
                gated=metric(test, selected if eligible else np.zeros(len(test), int)),
                baseline=metric(test, np.zeros(len(test), int)),
                compact=metric(test, np.ones(len(test), int)),
            )
    summary = {
        k: aggregate([output[f][k] for f in families]) for k in ("candidate", "gated", "compact")
    }
    campaign.write_json(OUT / "results.json", dict(outer=output, macro=summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    run()
