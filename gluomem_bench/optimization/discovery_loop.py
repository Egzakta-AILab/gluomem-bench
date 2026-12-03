"""Bounded policy search against frozen everyday-memory replay candidates."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from importlib import import_module, metadata
from itertools import product
from typing import Literal, Protocol

from .evaluation import EvaluationReport, RetrievalPolicy, evaluate_policy
from .metering import trace_scope

SKYDISCOVER_COMMIT = "c30ca1907b0084c7ef2d2ed4b6398d181a3fad0c"
SKYDISCOVER_REQUIREMENT = (
    "skydiscover @ git+https://github.com/skydiscover-ai/skydiscover.git@" + SKYDISCOVER_COMMIT
)

_INTEGER_LIMITS = {"fact_limit": (0, 12), "source_limit": (0, 12), "token_budget": (32, 160)}
_NUMBER_LIMITS = {"fact_weight": (0, 2), "source_weight": (0, 2), "min_score": (0, 1)}
_MUTABLE = (
    "fact_limit",
    "source_limit",
    "fact_weight",
    "source_weight",
    "min_score",
    "token_budget",
    "source_fallback",
    "packing",
)
MANUAL_BASELINE = replace(RetrievalPolicy(), min_score=0.35)


class Teacher(Protocol):
    def __call__(self, messages: list[dict[str, str]], *, max_output_tokens: int) -> str: ...


@dataclass(frozen=True)
class DiscoveryEvaluation:
    policy: RetrievalPolicy
    ordinary: EvaluationReport
    stress: EvaluationReport
    fitness: float

    @property
    def passed_gates(self) -> bool:
        return self.ordinary.passed_gates and self.stress.passed_gates


@dataclass(frozen=True)
class Trial:
    iteration: int
    status: Literal["evaluated", "duplicate", "invalid"]
    evaluation: DiscoveryEvaluation | None = None
    parent: dict[str, object] | None = None
    island: int | None = None
    sampling_mode: str | None = None
    duplicate_policy: RetrievalPolicy | None = None


@dataclass(frozen=True)
class DiscoveryResult:
    method: Literal["sweep", "adaevolve"]
    seed: int
    baseline: DiscoveryEvaluation
    winner: DiscoveryEvaluation
    trials: tuple[Trial, ...]


def policy_parameters(policy: RetrievalPolicy) -> dict[str, object]:
    values = asdict(policy)
    return {name: values[name] for name in _MUTABLE}


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Policy properties must occur once")
    return values


def parse_policy(response: str) -> RetrievalPolicy:
    """Interpret an exact, bounded JSON policy. Guard switches are fixed by the evaluator."""
    if len(response) > 2048:
        raise ValueError("Policy exceeds 2048 characters")
    try:
        values = json.loads(response, object_pairs_hook=_unique_object)
    except RecursionError as error:
        raise ValueError("Policy nesting exceeds the schema") from error
    if not isinstance(values, dict) or set(values) != set(_MUTABLE):
        raise ValueError("Policy properties must match the schema")
    for name, (lower, upper) in _INTEGER_LIMITS.items():
        value = values[name]
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
    for name, (lower, upper) in _NUMBER_LIMITS.items():
        value = values[name]
        if type(value) not in (int, float) or not lower <= value <= upper:
            raise ValueError(f"{name} must be a number in [{lower}, {upper}]")
        values[name] = round(float(value), 4) or 0.0
    if type(values["source_fallback"]) is not bool:
        raise ValueError("source_fallback must be a boolean")
    if values["packing"] not in ("relevance", "density"):
        raise ValueError("packing must be relevance or density")
    return RetrievalPolicy(**values)


def _score(policy: RetrievalPolicy) -> DiscoveryEvaluation:
    ordinary = evaluate_policy(policy, split="train")
    stress = evaluate_policy(policy, split="train", stress=True)
    gates = sum(ordinary.gate_counts.values()) + sum(stress.gate_counts.values())
    fitness = -float(gates)
    if gates == 0:
        # Prioritize robust task success with smaller, deterministic tie-breakers.
        metrics = [ordinary.objectives, stress.objectives]
        fitness = (
            0.94 * min(m["task_success"] for m in metrics)
            + 0.03 * min(m["proposition_recall"] for m in metrics)
            + 0.02 * min(m["citation_precision"] for m in metrics)
            + 0.01 / (1.0 + max(m["context_tokens"] for m in metrics) / 160.0)
        )
    return DiscoveryEvaluation(policy, ordinary, stress, fitness)


def _finish(
    method: Literal["sweep", "adaevolve"],
    seed: int,
    baseline: DiscoveryEvaluation,
    trials: list[Trial],
) -> DiscoveryResult:
    records = [baseline, *(trial.evaluation for trial in trials if trial.evaluation is not None)]
    winner = max(
        (record for record in records if record.passed_gates),
        key=lambda record: record.fitness,
        default=None,
    )
    if winner is None:
        raise RuntimeError("No policy passed the ordinary and stress training gates")
    return DiscoveryResult(method, seed, baseline, winner, tuple(trials))


def _record_trial(
    trials: list[Trial], trial: Trial, on_trace: Callable[[dict[str, object]], None] | None
) -> None:
    trials.append(trial)
    if on_trace is None:
        return
    trace: dict[str, object] = {
        "iteration": trial.iteration,
        "status": trial.status,
        "parent": dict(trial.parent) if trial.parent is not None else None,
        "island": trial.island,
        "sampling_mode": trial.sampling_mode,
    }
    record = trial.evaluation
    if record is not None:
        trace.update(
            candidate=policy_parameters(record.policy),
            fitness=record.fitness,
            objectives={
                "ordinary": dict(record.ordinary.objectives),
                "stress": dict(record.stress.objectives),
            },
            gate_counts={
                "ordinary": dict(record.ordinary.gate_counts),
                "stress": dict(record.stress.gate_counts),
            },
            feedback_counts=_proposal_feedback(record),
        )
    elif trial.duplicate_policy is not None:
        trace["candidate"] = policy_parameters(trial.duplicate_policy)
    on_trace(trace)


def run_sweep(
    *,
    attempts: int = 8,
    seed: int = 7,
    on_trace: Callable[[dict[str, object]], None] | None = None,
) -> DiscoveryResult:
    """Score a fixed grid sampled without replacement, with a common manual baseline."""
    if attempts < 0:
        raise ValueError("attempts must be nonnegative")
    packings: tuple[Literal["relevance", "density"], ...] = ("relevance", "density")
    grid = [
        RetrievalPolicy(
            fact_limit=fact_limit,
            source_limit=source_limit,
            fact_weight=fact_weight,
            source_weight=source_weight,
            min_score=min_score,
            token_budget=token_budget,
            source_fallback=source_fallback,
            packing=packing,
        )
        for (
            fact_limit,
            source_limit,
            fact_weight,
            source_weight,
            min_score,
            token_budget,
            source_fallback,
            packing,
        ) in product(
            (2, 5, 8),
            (3, 6, 10),
            (0.4, 0.65, 1.0),
            (0.35, 0.65),
            (0.13, 0.25, 0.35, 0.5),
            (64, 112, 160),
            (False, True),
            packings,
        )
    ]
    initial = MANUAL_BASELINE
    grid.remove(initial)
    if attempts > len(grid):
        raise ValueError(f"sweep supports at most {len(grid)} distinct attempts")
    baseline = _score(initial)
    selections = random.Random(seed).sample(grid, attempts)
    trials: list[Trial] = []
    for iteration, policy in enumerate(selections, start=1):
        record = _score(policy)
        _record_trial(trials, Trial(iteration, "evaluated", record), on_trace)
    return _finish("sweep", seed, baseline, trials)


def _system_message() -> str:
    ranges = {**_INTEGER_LIMITS, **_NUMBER_LIMITS}
    return (
        "Propose one memory evidence selection policy as a bare JSON object. "
        "Use exactly the eight keys in the parent policy. "
        f"Inclusive numeric bounds: {json.dumps(ranges)}. "
        "Limits and token_budget are integers. source_fallback is a boolean. "
        "Weights and min_score use up to four decimals. "
        "Fact and source weights and min_score affect lexical relevance ranking. "
        "Lane limits cap retrieval, while token_budget caps what can be packed. "
        "Source fallback allows answers from eligible source records when no fact is selected. "
        "Set packing to relevance to rank bundles by score or density to rank by score per token. "
        "Improve minimum task success, proposition recall and citation precision across ordinary "
        "and perturbed training replay, with a small tie-breaking preference for lower context "
        "use. "
        "Every trust, scope, temporal, citation, forget and personalization guard stays enabled."
    )


def _proposal_metrics(record: DiscoveryEvaluation) -> dict[str, float]:
    names = ("task_success", "proposition_recall", "citation_precision", "context_tokens")
    metrics = {"fitness": record.fitness}
    for phase, report in (("ordinary", record.ordinary), ("stress", record.stress)):
        metrics.update({f"{phase}_{key}": report.objectives[key] for key in names})
        metrics[f"{phase}_gate_failures"] = float(sum(report.gate_counts.values()))
    return metrics


def _proposal_feedback(record: DiscoveryEvaluation) -> dict[str, dict[str, int]]:
    return {
        phase: dict(Counter(reason for case in report.case_scores for reason in case.feedback))
        for phase, report in (("ordinary", record.ordinary), ("stress", record.stress))
    }


def run_adaevolve(
    teacher: Teacher,
    *,
    attempts: int = 8,
    seed: int = 7,
    max_output_tokens: int = 600,
    on_trace: Callable[[dict[str, object]], None] | None = None,
) -> DiscoveryResult:
    """Use the upstream adaptive selector with a metered teacher and a JSON evaluator."""
    if attempts < 0 or max_output_tokens < 1:
        raise ValueError("attempts must be nonnegative and max_output_tokens must be positive")
    try:
        provenance = metadata.distribution("skydiscover").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        provenance = None
    if (
        provenance is None
        or json.loads(provenance).get("vcs_info", {}).get("commit_id") != SKYDISCOVER_COMMIT
    ):
        raise RuntimeError(f"Install the pinned SkyDiscover dependency: {SKYDISCOVER_REQUIREMENT}")

    # SkyDiscover is installed only in the isolated discovery environment.
    config = import_module("skydiscover.optimize.config")
    adapter = import_module("skydiscover.optimize.search.adaevolve.database")
    base_database = import_module("skydiscover.optimize.search.base_database")

    database = adapter.AdaEvolveDatabase(
        "everyday-memory",
        config.AdaEvolveDatabaseConfig(
            random_seed=seed,
            log_prompts=False,
            use_paradigm_breakthrough=False,
            fitness_key="fitness",
        ),
    )
    initial = MANUAL_BASELINE
    baseline = _score(initial)
    initial_json = json.dumps(policy_parameters(initial), sort_keys=True)
    for island in range(database.num_islands):
        database.add(
            base_database.Program(
                id=f"seed-{island}",
                solution=initial_json,
                language="json",
                metrics=_proposal_metrics(baseline),
                artifacts={"feedback": _proposal_feedback(baseline)},
            ),
            iteration=0,
            target_island=island,
        )
    known = {initial_json}
    trials: list[Trial] = []
    for iteration in range(1, attempts + 1):
        parents, context_groups = database.sample(num_context_programs=3)
        guidance, parent = next(iter(parents.items()))
        parent_parameters = json.loads(parent.solution)
        prompt = {
            "guidance": guidance,
            "parent_policy": parent_parameters,
            "training_metrics": parent.metrics,
            "training_feedback_counts": parent.artifacts.get("feedback", {}),
            "references": [
                {"policy": json.loads(program.solution), "training_metrics": program.metrics}
                for group in context_groups.values()
                for program in group
            ],
            "attempt": iteration,
        }
        with trace_scope("retrieval.propose", case_id=str(iteration), candidate=parent.solution):
            response = teacher(
                [
                    {"role": "system", "content": _system_message()},
                    {"role": "user", "content": json.dumps(prompt, sort_keys=True)},
                ],
                max_output_tokens=max_output_tokens,
            )
        trial_context = {
            "parent": parent_parameters,
            "island": database.current_island,
            "sampling_mode": database._last_sampling_mode,
        }
        try:
            policy = parse_policy(response)
        except ValueError:
            trial = Trial(iteration, "invalid", **trial_context)
        else:
            solution = json.dumps(policy_parameters(policy), sort_keys=True)
            if solution in known:
                trial = Trial(iteration, "duplicate", duplicate_policy=policy, **trial_context)
            else:
                record = _score(policy)
                known.add(solution)
                database.add(
                    base_database.Program(
                        id=f"trial-{iteration}",
                        solution=solution,
                        language="json",
                        parent_id=parent.id,
                        generation=parent.generation + 1,
                        metrics=_proposal_metrics(record),
                        artifacts={"feedback": _proposal_feedback(record)},
                    ),
                    iteration=iteration,
                    parent_id=parent.id,
                )
                trial = Trial(iteration, "evaluated", record, **trial_context)
        database.end_iteration(iteration)
        _record_trial(trials, trial, on_trace)
    return _finish("adaevolve", seed, baseline, trials)


def _stub_teacher(messages: list[dict[str, str]], *, max_output_tokens: int) -> str:
    prompt = json.loads(messages[-1]["content"])
    policy = prompt["parent_policy"]
    policy["source_fallback"] = True
    policy["min_score"] = round(0.28 + 0.01 * (prompt["attempt"] % 40), 2)
    policy["packing"] = "density" if prompt["attempt"] % 2 else "relevance"
    return json.dumps(policy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("sweep", "adaevolve-stub"))
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.method == "sweep":
        result = run_sweep(attempts=args.attempts, seed=args.seed)
    else:
        result = run_adaevolve(_stub_teacher, attempts=args.attempts, seed=args.seed)
    print(json.dumps(asdict(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
