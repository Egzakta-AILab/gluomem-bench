"""Local search over a bounded evidence retrieval program."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from importlib import import_module, metadata
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .multitask_data import ContextUnit, MemorySample

BYTE_BUDGET = 2048
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class Program:
    """Executable retrieval choices. There is no free-form code or query override."""

    architecture: Literal["turn", "window", "fusion"] = "turn"
    window: int = 0
    neighbors: int = 0
    pack: Literal["rank", "density"] = "rank"

    def encode(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def decode(cls, text: str) -> Program:
        if len(text) > 256:
            raise ValueError("Program is longer than 256 characters")
        decoded = json.loads(text)
        if type(decoded) is not dict or set(decoded) != set(asdict(cls())):
            raise ValueError("Unexpected retrieval program keys")
        candidate = cls(**decoded)
        if (
            candidate.encode() != text
            or candidate.architecture not in ("turn", "window", "fusion")
            or type(candidate.window) is not int
            or candidate.window not in (0, 1, 2)
            or (candidate.architecture == "turn") != (candidate.window == 0)
            or type(candidate.neighbors) is not int
            or candidate.neighbors not in (0, 1)
            or candidate.pack not in ("rank", "density")
        ):
            raise ValueError("Retrieval program is outside the bounded language")
        return candidate


BASELINE = Program()
PROGRAM_BASELINE = BASELINE
PROGRAM_CHALLENGER = Program("fusion", 1)
ARCHITECTURE_CONTROLS = (Program("window", 1), PROGRAM_CHALLENGER)
_PACKING: tuple[Literal["rank", "density"], ...] = ("rank", "density")
PROGRAMS = tuple(
    Program(architecture, window, neighbors, pack)
    for architecture, windows in (("turn", (0,)), ("window", (1, 2)), ("fusion", (1, 2)))
    for window, neighbors, pack in product(windows, (0, 1), _PACKING)
)


class _BM25:
    def __init__(self, documents: Sequence[Counter[str]]) -> None:
        self.count = len(documents)
        lengths = [doc.total() for doc in documents]
        mean = fmean(lengths) if lengths else 1
        self.normalizers = [1.2 * (0.25 + 0.75 * length / (mean or 1)) for length in lengths]
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, doc in enumerate(documents):
            for term, count in doc.items():
                self.postings[term].append((index, count))

    def rank(self, terms: tuple[str, ...]) -> tuple[tuple[int, float], ...]:
        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            entries = self.postings.get(term, ())
            idf = math.log1p((self.count - len(entries) + 0.5) / (len(entries) + 0.5))
            for index, count in entries:
                scores[index] += idf * count * 2.2 / (count + self.normalizers[index])
        return tuple(sorted(scores.items(), key=lambda hit: (-hit[1], hit[0])))


def _terms(text: str) -> tuple[str, ...]:
    return tuple(_WORDS.findall(text.casefold()))


class _History:
    def __init__(self, units: tuple[ContextUnit, ...]) -> None:
        self.units = units
        self.documents = tuple(Counter(_terms(unit.text)) for unit in units)
        self._rankers: dict[int, _BM25] = {}

    def nearby(self, index: int, radius: int) -> tuple[int, ...]:
        """Keep windows in the same session when the corpus records boundaries."""
        session = getattr(self.units[index], "session_id", None)
        start = end = index
        while start > max(0, index - radius):
            if getattr(self.units[start - 1], "session_id", None) != session:
                break
            start -= 1
        while end < min(len(self.units) - 1, index + radius):
            if getattr(self.units[end + 1], "session_id", None) != session:
                break
            end += 1
        return tuple(range(start, end + 1))

    def ranker(self, radius: int) -> _BM25:
        if radius not in self._rankers:
            self._rankers[radius] = self._build_ranker(radius)
        return self._rankers[radius]

    def _build_ranker(self, radius: int) -> _BM25:
        if not radius:
            return _BM25(self.documents)
        windows = []
        for index in range(len(self.units)):
            terms: Counter[str] = Counter()
            for neighbor in self.nearby(index, radius):
                terms.update(self.documents[neighbor])
            windows.append(terms)
        return _BM25(windows)


class _Request:
    """The query path sees only a query and its chronological source units."""

    def __init__(self, query: str, history: _History) -> None:
        self.query = tuple(sorted(set(_terms(query))))
        self.history = history
        self._rankings: dict[int, tuple[tuple[int, float], ...]] = {}

    def rank(self, radius: int) -> tuple[tuple[int, float], ...]:
        if radius not in self._rankings:
            self._rankings[radius] = self.history.ranker(radius).rank(self.query)
        return self._rankings[radius]

    @cached_property
    def sizes(self) -> tuple[int, ...]:
        return tuple(len(unit.text.encode("utf-8")) + 1 for unit in self.history.units)

    def pack(self, program: Program, budget: int) -> tuple[tuple[ContextUnit, ...], int]:
        if budget < 0:
            raise ValueError("Byte budget must be nonnegative")
        if program.architecture == "fusion":
            fused: dict[int, float] = defaultdict(float)
            for ranking in (self.rank(0), self.rank(program.window)):
                for rank, (index, _) in enumerate(ranking, start=1):
                    fused[index] += 1 / (60 + rank)
            hits = sorted(fused.items(), key=lambda hit: (-hit[1], hit[0]))
        else:
            hits = self.rank(program.window)
        if program.pack == "density":
            hits = sorted(hits, key=lambda hit: (-hit[1] / math.sqrt(self.sizes[hit[0]]), hit[0]))

        selected: set[int] = set()
        used = 0
        for index, _ in hits:
            neighbors = sorted(
                self.history.nearby(index, program.neighbors),
                key=lambda neighbor: (abs(neighbor - index), neighbor),
            )
            if index in selected or used + self.sizes[index] > budget:
                continue
            for neighbor in neighbors:
                if neighbor not in selected and used + self.sizes[neighbor] <= budget:
                    used += self.sizes[neighbor]
                    selected.add(neighbor)
        return tuple(self.history.units[index] for index in sorted(selected)), used

    def select(self, program: Program, budget: int) -> tuple[frozenset[str], int]:
        packed, used = self.pack(program, budget)
        return frozenset(unit.id for unit in packed), used


@dataclass(frozen=True)
class RetrievedEvidence:
    units: tuple[ContextUnit, ...]
    bytes_used: int

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(unit.id for unit in self.units)

    @property
    def text(self) -> str:
        return "".join(f"{unit.text}\n" for unit in self.units)


def retrieve(
    query: str,
    units: Sequence[ContextUnit],
    program: Program = PROGRAM_BASELINE,
    *,
    budget_bytes: int = BYTE_BUDGET,
) -> RetrievedEvidence:
    """Pack whole source units and return the exact UTF-8-budgeted text in source order."""
    packed, used = _Request(query, _History(tuple(units))).pack(program, budget_bytes)
    return RetrievedEvidence(packed, used)


@dataclass(frozen=True)
class _Observation:
    group: str
    request: _Request
    support: frozenset[str]


Stratum = tuple[str, str]
Metrics = dict[str, float | int]


class _Split:
    def __init__(self, rows: Sequence[MemorySample], split: str, budget: int) -> None:
        self.budget = budget
        groups: dict[Stratum, list[_Observation]] = defaultdict(list)
        histories: dict[tuple[str, str, tuple[ContextUnit, ...]], _History] = {}
        for row in rows:
            if row.split != split or not row.support_ids:
                continue
            units = tuple(row.units)
            key = (row.dataset, row.group, units)
            if key not in histories:
                histories[key] = _History(units)
            support = frozenset(row.support_ids)
            if not support <= {unit.id for unit in units}:
                raise ValueError(f"Unresolvable support annotation in {row.dataset}/{row.task}")
            groups[row.dataset, row.task].append(
                _Observation(row.group, _Request(row.query, histories[key]), support)
            )
        self.strata = tuple(sorted(groups))
        self.groups = groups
        self.cache: dict[tuple[Program, Stratum], Metrics] = {}

    def measure(self, program: Program, stratum: Stratum) -> Metrics:
        key = program, stratum
        if key not in self.cache:
            groups: dict[str, list[tuple[float, bool, int]]] = defaultdict(list)
            for row in self.groups[stratum]:
                selected, cost = row.request.select(program, self.budget)
                recall = len(selected & row.support) / len(row.support)
                groups[row.group].append((recall, recall == 1, cost))
            recall, all_support, cost = (
                fmean(fmean(values[index] for values in group) for group in groups.values())
                for index in range(3)
            )
            self.cache[key] = {
                "cases": len(self.groups[stratum]),
                "groups": len(groups),
                "empty_contexts": sum(
                    cost == 0 for group in groups.values() for _, _, cost in group
                ),
                "recall": recall,
                "all_support": all_support,
                "mean_bytes": cost,
                "fitness": (recall + all_support) / 2,
            }
        return self.cache[key]

    def fitness(self, program: Program, strata: Sequence[Stratum] | None = None) -> float:
        return fmean(self.measure(program, stratum)["fitness"] for stratum in strata or self.strata)

    def report(self, program: Program, strata: Sequence[Stratum] | None = None) -> dict:
        strata = strata or self.strata
        return {
            "program": asdict(program),
            "fitness": self.fitness(program, strata),
            "strata": [
                {"dataset": dataset, "task": task, **self.measure(program, (dataset, task))}
                for dataset, task in strata
            ],
        }


class _Mutation:
    """A reproducible local proposer shared by both optimizer backends."""

    def __init__(self, seed: int) -> None:
        self.random = random.Random(seed)
        self.seen = {BASELINE}

    def next(self, parent: Program, *, weak_recall: bool) -> Program | None:
        available = [program for program in PROGRAMS if program not in self.seen]
        if not available:
            return None
        self.random.shuffle(available)
        parent_values = asdict(parent)

        def priority(program: Program) -> tuple[int, bool]:
            values = asdict(program)
            # The window radius and architecture together identify one ranking operation.
            changes = (program.architecture, program.window) != (parent.architecture, parent.window)
            distance = int(changes) + sum(
                values[key] != parent_values[key] for key in ("neighbors", "pack")
            )
            changes_packing = program.pack != parent.pack or program.neighbors != parent.neighbors
            return distance, changes_packing == weak_recall

        candidate = min(available, key=priority)
        self.seen.add(candidate)
        return candidate


class _QuietLogger:
    def log(self, message: str) -> None:
        pass


def _run_gepa(train: _Split, attempts: int, seed: int) -> tuple[Program, dict]:
    from gepa import optimize
    from gepa.core.adapter import EvaluationBatch
    from gepa.core.state import GEPAState

    mutation = _Mutation(seed)
    proposed: list[dict] = []

    class Adapter:
        propose_new_texts = None

        def evaluate(self, batch, candidate, capture_traces=False):
            program = Program.decode(candidate["retrieval"])
            outputs = [train.measure(program, stratum) for stratum in batch]
            scores = [output["fitness"] for output in outputs]
            return EvaluationBatch(outputs, scores, outputs if capture_traces else None)

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {"retrieval": eval_batch.trajectories}

    def propose(candidate, reflective_dataset, components_to_update):
        if len(proposed) >= attempts:
            return {}
        rows = reflective_dataset["retrieval"]
        parent = Program.decode(candidate["retrieval"])
        program = mutation.next(parent, weak_recall=fmean(row["recall"] for row in rows) < 0.80)
        if program is None:
            return {}
        proposed.append({"program": asdict(program), "parent": asdict(parent)})
        return {"retrieval": program.encode()}

    def stop(gepa_state: GEPAState) -> bool:
        return len(proposed) >= attempts

    # Whole training strata are GEPA's selection instances. The grouped development
    # split is constructed only after optimization and is never passed to GEPA.
    strata = list(train.strata)
    result = optimize(
        seed_candidate={"retrieval": BASELINE.encode()},
        trainset=strata,
        valset=strata,
        adapter=Adapter(),
        custom_candidate_proposer=propose,
        candidate_selection_strategy="pareto",
        reflection_minibatch_size=len(strata),
        max_metric_calls=len(strata) * (1 + 3 * attempts),
        stop_callbacks=stop,
        seed=seed,
        track_best_outputs=False,
        logger=_QuietLogger(),
        use_merge=False,
        skip_perfect_score=False,
    )
    winner = Program.decode(result.candidates[result.best_idx]["retrieval"])
    return winner, {
        "engine": "GEPA",
        "proposal": "deterministic metric-guided mutation",
        "proposals": proposed,
        "accepted": len(result.candidates) - 1,
        "metric_calls": result.total_metric_calls,
        "evaluated": [
            {"program": trial["program"], "fitness": train.fitness(Program(**trial["program"]))}
            for trial in proposed
        ],
        "candidates": [
            {"program": asdict(program), "fitness": train.fitness(program)}
            for candidate in result.candidates
            for program in (Program.decode(candidate["retrieval"]),)
        ],
    }


def _adaevolve(
    score: Callable[[Program], dict],
    attempts: int,
    seed: int,
) -> tuple[Program, dict]:
    # The isolated Python 3.13 runtime needs only the search package.
    from .discovery_loop import SKYDISCOVER_COMMIT, SKYDISCOVER_REQUIREMENT

    try:
        provenance = metadata.distribution("skydiscover").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        provenance = None
    if (
        not provenance
        or json.loads(provenance).get("vcs_info", {}).get("commit_id") != SKYDISCOVER_COMMIT
    ):
        raise RuntimeError(f"Install the pinned SkyDiscover dependency: {SKYDISCOVER_REQUIREMENT}")

    config = import_module("skydiscover.optimize.config")
    adaevolve = import_module("skydiscover.optimize.search.adaevolve.database")
    program_type = import_module("skydiscover.optimize.search.base_database").Program
    database = adaevolve.AdaEvolveDatabase(
        "multitask-memory",
        config.AdaEvolveDatabaseConfig(
            random_seed=seed,
            log_prompts=False,
            use_paradigm_breakthrough=False,
            fitness_key="fitness",
        ),
    )
    mutation = _Mutation(seed)

    def metrics(program: Program) -> dict:
        report = score(program)
        return {
            "fitness": report["fitness"],
            "recall": fmean(row["recall"] for row in report["strata"]),
        }

    for island in range(database.num_islands):
        database.add(
            program_type(
                id=f"seed-{island}",
                solution=BASELINE.encode(),
                language="json",
                metrics=metrics(BASELINE),
            ),
            iteration=0,
            target_island=island,
        )

    evaluated = [BASELINE]
    proposed = []
    for iteration in range(1, attempts + 1):
        parents, _ = database.sample(num_context_programs=3)
        parent = next(iter(parents.values()))
        parent_program = Program.decode(parent.solution)
        program = mutation.next(parent_program, weak_recall=parent.metrics["recall"] < 0.80)
        if program is None:
            break
        proposed.append(
            {
                "program": asdict(program),
                "parent": asdict(parent_program),
                "island": database.current_island,
            }
        )
        database.add(
            program_type(
                id=f"trial-{iteration}",
                solution=program.encode(),
                language="json",
                parent_id=parent.id,
                generation=parent.generation + 1,
                metrics=metrics(program),
            ),
            iteration=iteration,
            parent_id=parent.id,
        )
        database.end_iteration(iteration)
        evaluated.append(program)
    evaluated_reports = [score(program) for program in evaluated]
    winner = evaluated[max(range(len(evaluated)), key=lambda i: evaluated_reports[i]["fitness"])]
    return winner, {
        "engine": "AdaEvolve",
        "proposal": "deterministic metric-guided mutation",
        "proposals": proposed,
        "accepted": len(evaluated) - 1,
        "candidates": [
            {"program": report["program"], "fitness": report["fitness"]}
            for report in evaluated_reports
        ],
    }


def _run_adaevolve(
    train: _Split, attempts: int, seed: int, python: Path | None
) -> tuple[Program, dict]:
    if python is None:
        return _adaevolve(train.report, attempts, seed)

    with subprocess.Popen(
        [
            str(python.resolve()),
            "-m",
            "gluomem_bench.optimization.multitask_search",
            "_adaevolve-worker",
            str(attempts),
            str(seed),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ) as child:
        assert child.stdin is not None and child.stdout is not None
        try:
            for line in child.stdout:
                message = json.loads(line)
                if result := message.get("result"):
                    if child.wait() != 0:
                        raise RuntimeError("AdaEvolve subprocess failed after returning a result")
                    winner, trace = result
                    return Program.decode(winner), trace
                program = Program.decode(message["evaluate"])
                print(json.dumps(train.report(program)), file=child.stdin, flush=True)
            raise RuntimeError(f"AdaEvolve subprocess exited without a result ({child.wait()})")
        finally:
            if child.poll() is None:
                child.terminate()


def _adaevolve_worker(attempts: int, seed: int) -> None:
    # The worker receives aggregate training scores. Source text and held-out rows
    # remain in the evaluator process.
    def score(program: Program) -> dict:
        print(json.dumps({"evaluate": program.encode()}), flush=True)
        return json.loads(sys.stdin.readline())

    winner, trace = _adaevolve(score, attempts, seed)
    print(json.dumps({"result": (winner.encode(), trace)}), flush=True)


def run_experiment(
    rows: Sequence[MemorySample],
    *,
    method: Literal["sweep", "gepa", "adaevolve"] = "sweep",
    attempts: int = 8,
    seed: int = 42,
    byte_budget: int = BYTE_BUDGET,
    evaluate_dev: bool = True,
    adaevolve_python: Path | None = None,
) -> dict:
    """Select on training evidence, then measure the frozen comparison on grouped dev."""
    if not 1 <= attempts < len(PROGRAMS) or byte_budget < 1:
        raise ValueError("Invalid search attempts or byte budget")
    if method not in ("sweep", "gepa", "adaevolve"):
        raise ValueError("Unknown optimization method")
    _verify_groups(rows)
    train = _Split(rows, "train", byte_budget)
    if len({dataset for dataset, _ in train.strata}) < 2:
        raise ValueError("Joint search requires positive-evidence training on multiple datasets")
    if method == "sweep":
        trials = random.Random(seed).sample(list(PROGRAMS[1:]), attempts)
        evaluated = [BASELINE, *trials]
        winner = max(evaluated, key=train.fitness)
        trace = {
            "engine": "uniform random sweep without replacement",
            "accepted": attempts,
            "candidates": [
                {"program": asdict(program), "fitness": train.fitness(program)}
                for program in evaluated
            ],
        }
    elif method == "gepa":
        winner, trace = _run_gepa(train, attempts, seed)
    else:
        winner, trace = _run_adaevolve(train, attempts, seed, adaevolve_python)
    comparison = dict(
        zip(
            ("turn", "window", "fusion", "winner"),
            (BASELINE, *ARCHITECTURE_CONTROLS, winner),
            strict=True,
        )
    )
    report: dict[str, Any] = {
        "method": method,
        "byte_budget": byte_budget,
        "byte_accounting": "UTF-8 source text plus one newline byte per selected unit",
        "attempts": attempts,
        "seed": seed,
        "selection": trace,
        "train": {name: train.report(program) for name, program in comparison.items()},
    }
    if evaluate_dev:
        dev = _Split(rows, "dev", byte_budget)
        if not dev.strata:
            raise ValueError("No positive-evidence grouped development rows")
        report["dev"] = {name: dev.report(program) for name, program in comparison.items()}
        common = sorted(set(train.strata) & set(dev.strata))
        report["paired_strata"] = [{"dataset": dataset, "task": task} for dataset, task in common]
    return report


def _verify_groups(rows: Sequence[MemorySample]) -> None:
    group_split: dict[tuple[str, str], str] = {}
    for row in rows:
        if row.split in ("train", "dev", "sealed"):
            key = row.dataset, row.group
            if group_split.setdefault(key, row.split) != row.split:
                raise ValueError("A source group crosses experiment splits")


def evaluate_frozen(rows: Sequence[MemorySample], selections: Sequence[dict]) -> dict:
    """Evaluate the fixed controls and preselected training winners in one grouped-dev pass."""
    if not selections or any("dev" in selection for selection in selections):
        raise ValueError("Use training-only selection reports to freeze the comparison")
    first = selections[0]
    budget = first["byte_budget"]
    if any(
        (
            selection["byte_budget"],
            selection["attempts"],
            selection["seed"],
            selection["train"]["turn"],
        )
        != (budget, first["attempts"], first["seed"], first["train"]["turn"])
        for selection in selections
    ):
        raise ValueError("Selections must share the byte budget, attempts, seed, and baseline")
    comparison = dict(
        zip(("turn", "window", "fusion"), (BASELINE, *ARCHITECTURE_CONTROLS), strict=True)
    )
    selection_by_method = {selection["method"]: selection for selection in selections}
    if len(selection_by_method) != len(selections):
        raise ValueError("Selection files must represent distinct optimizer methods")
    for method, selection in selection_by_method.items():
        encoded = json.dumps(selection["train"]["winner"]["program"], sort_keys=True)
        comparison[f"{method}_winner"] = Program.decode(encoded)
    _verify_groups(rows)
    dev = _Split(rows, "dev", budget)
    if not dev.strata:
        raise ValueError("No positive-evidence grouped development rows")
    train = _Split(rows, "train", budget)
    if train.report(BASELINE) != first["train"]["turn"]:
        raise ValueError("Frozen selections use a different training baseline")
    common = sorted(set(train.strata) & set(dev.strata))
    diagnostic = _Split(rows, "diagnostic", budget)
    return {
        "byte_budget": budget,
        "byte_accounting": first["byte_accounting"],
        "attempts": first["attempts"],
        "seed": first["seed"],
        "dev": {name: dev.report(program) for name, program in comparison.items()},
        "train": {name: train.report(program) for name, program in comparison.items()},
        "diagnostic": (
            {name: diagnostic.report(program) for name, program in comparison.items()}
            if diagnostic.strata
            else {}
        ),
        "paired_strata": [{"dataset": dataset, "task": task} for dataset, task in common],
    }


def _benchmark_family(dataset: str) -> str:
    if dataset in ("longmemeval_s", "longmemeval_oracle", "longmemeval_s_disjoint"):
        return "longmemeval"
    return dataset


def evaluate_leave_one_benchmark_out(
    rows: Sequence[MemorySample], *, byte_budget: int = BYTE_BUDGET
) -> dict:
    """Fit each fold on the other benchmark families and score the omitted grouped dev."""
    if byte_budget < 1:
        raise ValueError("Byte budget must be positive")
    _verify_groups(rows)
    train = _Split(rows, "train", byte_budget)
    families = sorted({_benchmark_family(dataset) for dataset, _ in train.strata})
    if len(families) < 3:
        raise ValueError(
            "Leave-one-benchmark-out requires three positive-evidence training families"
        )

    folds: dict[str, dict[str, Any]] = {}
    for family in families:
        fitted_strata = [s for s in train.strata if _benchmark_family(s[0]) != family]
        candidate_scores = [train.fitness(candidate, fitted_strata) for candidate in PROGRAMS]
        best = max(range(len(PROGRAMS)), key=candidate_scores.__getitem__)
        folds[family] = {
            "selected_index": best,
            "training_baseline": train.report(BASELINE, fitted_strata),
            "training_selected": train.report(PROGRAMS[best], fitted_strata),
            "candidate_training_scores": candidate_scores,
        }

    # Build this only after every fold's program and every training score are fixed.
    dev = _Split(rows, "dev", byte_budget)
    for family, fold in folds.items():
        target = [s for s in dev.strata if _benchmark_family(s[0]) == family]
        if not target:
            raise ValueError(f"No grouped development evidence for omitted family {family}")
        baseline = dev.report(BASELINE, target)
        selected = dev.report(PROGRAMS[fold["selected_index"]], target)
        fold.update(
            development_baseline=baseline,
            development_selected=selected,
            development_gain=selected["fitness"] - baseline["fitness"],
        )
    family_macro = {
        key: fmean(fold[f"development_{key}"]["fitness"] for fold in folds.values())
        for key in ("baseline", "selected")
    }
    stratum_macro = {
        key: fmean(
            stratum["fitness"]
            for fold in folds.values()
            for stratum in fold[f"development_{key}"]["strata"]
        )
        for key in ("baseline", "selected")
    }
    return {
        "method": "leave-one-benchmark-out exhaustive training-only selection",
        "byte_budget": byte_budget,
        "program_library": [asdict(program) for program in PROGRAMS],
        "tie_break": "first program in fixed library order",
        "family_macro": {
            **family_macro,
            "gain": family_macro["selected"] - family_macro["baseline"],
        },
        "stratum_macro": {
            **stratum_macro,
            "gain": stratum_macro["selected"] - stratum_macro["baseline"],
        },
        "folds": folds,
    }


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "_adaevolve-worker":
        _adaevolve_worker(int(sys.argv[2]), int(sys.argv[3]))
        return
    from .multitask_data import load_multitask_data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "method",
        choices=("sweep", "gepa", "adaevolve", "evaluate-frozen", "leave-one-benchmark-out"),
    )
    parser.add_argument("--data-dir", type=Path, action="append")
    parser.add_argument("--per-task", type=int, default=12)
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--byte-budget", type=int, default=BYTE_BUDGET)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--selection", type=Path, action="append", default=[])
    parser.add_argument("--adaevolve-python", type=Path)
    parser.add_argument("--beam-histories", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = args.data_dir or [Path("benchmarks_data")]
    source = load_multitask_data(paths, per_task=args.per_task, beam_histories=args.beam_histories)
    if args.method == "evaluate-frozen":
        selections = [json.loads(path.read_text(encoding="utf-8")) for path in args.selection]
        report = evaluate_frozen(source.samples, selections)
    elif args.method == "leave-one-benchmark-out":
        report = evaluate_leave_one_benchmark_out(source.samples, byte_budget=args.byte_budget)
    else:
        report = run_experiment(
            source.samples,
            method=args.method,
            attempts=args.attempts,
            seed=args.seed,
            byte_budget=args.byte_budget,
            evaluate_dev=not args.train_only,
            adaevolve_python=args.adaevolve_python,
        )
    report["inventory"] = source.inventory
    result = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
