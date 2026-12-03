"""Run frozen evidence-only formula search and read validation transfer."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from time import perf_counter

from gluomem_bench.optimization import scaled_ada, scaled_gepa
from gluomem_bench.optimization.fresh_lookup_panel import _provenance
from gluomem_bench.optimization.multitask_data import MemorySample, load_multitask_data
from gluomem_bench.optimization.multitask_live import key
from gluomem_bench.optimization.multitask_objective import TaskKey
from gluomem_bench.optimization.scaled_rank import BASE, RankCache
from gluomem_bench.optimization.scaled_symbolic import SEED, SPACE, FormulaIndex, SymbolicFormula

ATTEMPTS = 32
SEED_NUMBER = 42
HERE = Path(__file__).resolve().parent
METRICS = ("fitness", "all_support_at_20", "packed_complete", "packed_recall")


def read_receipt(path):
    content = path.read_bytes()
    return json.loads(content), sha256(content).hexdigest()


def write_receipt(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def outcomes(rows, retrieve):
    for row in rows:
        shortlist, packet = retrieve(row)
        support = set(row.support_ids)
        packed = set(packet.ids)
        top = support.issubset(shortlist)
        complete = support.issubset(packed)
        recall = len(support & packed) / len(support)
        yield row, (0.65 * complete + 0.25 * recall + 0.10 * top, top, complete, recall)


def averages(groups):
    group_scores = [
        tuple(fmean(vals) for vals in zip(*records, strict=True)) for records in groups.values()
    ]
    return dict(
        zip(METRICS, (fmean(vals) for vals in zip(*group_scores, strict=True)), strict=True)
    )


def report(rows, retrieve, *, transfer=False):
    cells = defaultdict(lambda: defaultdict(list))
    families = defaultdict(lambda: defaultdict(list))
    for case, metrics in outcomes(rows, retrieve):
        cells[case.dataset, case.task][case.group].append(metrics)
        families[case.dataset][case.group].append(metrics)
    strata = []
    dataset_tasks = defaultdict(list)
    for (dataset, task), groups in sorted(cells.items()):
        measures = averages(groups)
        strata.append({"dataset": dataset, "task": task, **measures})
        dataset_tasks[dataset].append(measures["fitness"])
    scores = [fmean(values) for values in dataset_tasks.values()]
    result = {"fitness": 0.8 * fmean(scores) + 0.2 * min(scores), "strata": strata}
    if transfer:
        family = {
            dataset: {
                **averages(groups),
                "groups": len(groups),
                "questions": sum(map(len, groups.values())),
            }
            for dataset, groups in families.items()
        }
        result |= {
            "families": family,
            "equal_family_group_macro": {
                metric: fmean(scores[metric] for scores in family.values()) for metric in METRICS
            },
        }
    return result


def random_search(evaluate: Callable[[dict], dict]) -> dict:
    rng = random.Random(SEED_NUMBER)
    draws = {tuple(SEED.values()): (SEED, evaluate(SEED))}
    while len(draws) < ATTEMPTS:
        values = tuple(rng.choice(choices) for choices in SPACE.values())
        if values not in draws:
            formula = dict(zip(SPACE, values, strict=True))
            draws[values] = (formula, evaluate(formula))
    winner, result = max(draws.values(), key=lambda pair: pair[1]["fitness"])
    return {
        "winner": winner,
        "winner_fitness": result["fitness"],
        "evaluations": [{"formula": formula, **record} for formula, record in draws.values()],
    }


def train(rows, index, sky_python, output):
    def evaluate(coefficients):
        program = SymbolicFormula(coefficients)
        return report(rows, lambda row: index.retrieve(row, program))

    methods = {
        "gepa": lambda: scaled_gepa.search(
            SEED, SPACE, evaluate, attempts=ATTEMPTS, seed=SEED_NUMBER
        ),
        "adaevolve": lambda: scaled_ada.search(
            SEED, SPACE, evaluate, attempts=ATTEMPTS, seed=SEED_NUMBER, python=sky_python
        ),
        "random": lambda: random_search(evaluate),
    }
    winners, timings = {}, {}
    for name, run in methods.items():
        started = perf_counter()
        result = run()
        timings[name] = perf_counter() - started
        winners[name] = {
            "formula": result["winner"],
            "training_fitness": result["winner_fitness"],
        }
        print(f"{name} trained in {timings[name]:.2f}s", flush=True)
        write_receipt(output / f"{name}-train.json", result)
    return winners, timings


def roster(cases: dict[TaskKey, MemorySample], panel: dict) -> tuple[MemorySample, ...]:
    encoded = json.dumps(panel["roster"], sort_keys=True, separators=(",", ":")).encode()
    if sha256(encoded).hexdigest() != panel["roster_sha256"]:
        raise ValueError("Panel roster hash does not match its audit")
    return tuple(cases[TaskKey(**record)] for record in panel["roster"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", action="append", required=True, type=Path)
    parser.add_argument("--sky-python", type=Path, default=scaled_ada.DEFAULT_PYTHON)
    args = parser.parse_args()
    started = perf_counter()
    audit, audit_sha = read_receipt(HERE.parent / "audit.json")
    summary, summary_sha = read_receipt(HERE.parent / "retrieval" / "summary.json")
    preregistration_sha = sha256((HERE / "preregistration.md").read_bytes()).hexdigest()
    data = load_multitask_data(args.data_dir, per_task=5000, prefer_support=False)
    if _provenance(data.inventory) != audit["dataset_hashes"]:
        raise ValueError("Corpus differs from the frozen campaign inputs")
    row_lookup = {key(row): row for row in data.samples}
    training = roster(row_lookup, audit["panels"]["proxy"])
    if len(training) != 952 or any(
        row.split != "train" or row.support_kind != "turn" or not row.support_ids
        for row in training
    ):
        raise ValueError("Training panel differs from the preregistered annotated proxy")
    print("Indexing 952 training rows", flush=True)
    index_started = perf_counter()
    index = FormulaIndex(training)
    indexed = perf_counter()
    winners, search_seconds = train(training, index, args.sky_python, HERE)
    freeze = {
        "method": "training-only selection",
        "winners": winners,
        "controls": {**summary["nominees"], "base": BASE},
        "training_roster_sha256": audit["panels"]["proxy"]["roster_sha256"],
        "validation_full_roster_sha256": audit["panels"]["validation"]["roster_sha256"],
        "audit_sha256": audit_sha,
        "primary_retrieval_summary_sha256": summary_sha,
        "preregistration_sha256": preregistration_sha,
        "evaluations_per_method": ATTEMPTS,
        "seed": SEED_NUMBER,
    }
    write_receipt(HERE / "frozen-formulas.json", freeze)
    print("Training winners frozen. Reading validation support.", flush=True)
    transfer_started = perf_counter()
    validation = roster(row_lookup, audit["panels"]["validation"])
    if len(validation) != 128:
        raise ValueError("Validation panel differs from the preregistered roster")
    eligible = tuple(
        row
        for row in validation
        if row.support_kind == "turn"
        and row.support_ids
        and row.task != "abstention"
        and not row.id.endswith("_abs")
    )
    if {row.dataset for row in eligible} != {"locomo", "beam_128k", "longmemeval_s_disjoint"}:
        raise ValueError("Validation support subset must cover the three annotated families")
    lexical = RankCache(eligible)
    validation_index = FormulaIndex(eligible, lexical)
    results = {
        name: report(
            eligible,
            lambda row, policy=policy: (
                lexical.candidate_ids(row, policy, 20),
                lexical.packet(row, policy),
            ),
            transfer=True,
        )
        for name, policy in freeze["controls"].items()
    }
    for name, winner in winners.items():
        formula = SymbolicFormula(winner["formula"])
        results[f"symbolic_{name}"] = report(
            eligible,
            lambda row, formula=formula: validation_index.retrieve(row, formula),
            transfer=True,
        )
    write_receipt(
        HERE / "transfer.json",
        {
            "freeze_sha256": sha256((HERE / "frozen-formulas.json").read_bytes()).hexdigest(),
            "validation_total": len(validation),
            "eligible": len(eligible),
            "eligible_group_count": len({(row.dataset, row.group) for row in eligible}),
            "results": results,
            "seconds": {
                "load": index_started - started,
                "training_feature_build": indexed - index_started,
                "search": search_seconds,
                "validation_transfer": perf_counter() - transfer_started,
            },
        },
    )
    for name, values in results.items():
        print(name, values["equal_family_group_macro"], flush=True)


if __name__ == "__main__":
    main()
