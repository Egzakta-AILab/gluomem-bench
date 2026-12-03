"""GEPA search over discrete reader packet policies using training task strata."""

from __future__ import annotations

import itertools
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from importlib import metadata

from .multitask_search import _QuietLogger
from .scaled_rank import _CHANNELS

Policy = dict[str, str | int]
Cell = tuple[str, str]
Teacher = Callable[[dict], Policy | str]

_DIAGNOSTIC_AXES = (
    (("miss_at_20", "miss_at20", "miss20", "miss@20"), ("ranker", "fusion", "depth")),
    (("packing_drops", "packing_drop", "packing_dropped"), ("pack", "neighbors", "depth")),
    (("unsupported", "unsupported_rate", "unsupported_count"), ("pack", "ranker", "neighbors")),
)
_DIAGNOSTICS = frozenset(name for names, _ in _DIAGNOSTIC_AXES for name in names) | {
    "n",
    "count",
    "support_cases",
}


def _score(value: object) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("GEPA fitness must be finite and between zero and one")
    return float(value)


def _report(raw: dict) -> dict:
    strata: dict[Cell, dict] = {}
    for row in raw["strata"]:
        cell = (row["dataset"], row["task"])
        if any(type(part) is not str or not part or len(part) > 96 for part in cell):
            raise ValueError("GEPA requires bounded dataset and task labels")
        if cell in strata:
            raise ValueError("Duplicate GEPA training stratum")
        diagnostics = {
            name: value
            for name, value in row.items()
            if name in _DIAGNOSTICS
            and type(value) in (int, float)
            and math.isfinite(value)
            and value >= 0
        }
        strata[cell] = {
            "dataset": cell[0],
            "task": cell[1],
            "fitness": _score(row["fitness"]),
            **diagnostics,
        }
    if not 1 <= len(strata) <= 64:
        raise ValueError("GEPA requires between one and 64 training strata")
    return {"fitness": _score(raw["fitness"]), "strata": [strata[cell] for cell in sorted(strata)]}


def _priority_axes(feedback: list[dict]) -> tuple[str, ...]:
    def burden(names: tuple[str, ...]) -> float:
        return sum(
            (1 - row["fitness"]) * next((row[name] for name in names if name in row), 0)
            for row in feedback
        )

    ordered = sorted(_DIAGNOSTIC_AXES, key=lambda group: -burden(group[0]))
    return tuple(dict.fromkeys(axis for _, axes in ordered for axis in axes))


def _policy_key(policy: Policy) -> str:
    return json.dumps(policy, sort_keys=True, separators=(",", ":"))


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Policy option names must be unique")
    return result


def search(
    base: Policy,
    space: Mapping[str, Sequence[str | int]],
    evaluate: Callable[[Policy], dict],
    *,
    attempts: int,
    seed: int,
    teacher: Teacher | None = None,
) -> dict:
    """Spend at most `attempts` distinct training evaluations, including the seed.

    GEPA's reflection and Pareto validation both operate on the training strata.
    An optional teacher can revise a local proposal using bounded aggregate feedback.
    Its output must be a complete policy within the declared executable search space.
    """
    from gepa import optimize
    from gepa.core.adapter import EvaluationBatch

    if type(attempts) is not int or attempts < 1:
        raise ValueError("GEPA requires at least one evaluation")
    allowed = {name: tuple(choices) for name, choices in space.items()}
    if not allowed or any(not choices for choices in allowed.values()):
        raise ValueError("GEPA requires a nonempty policy space")

    def validate(policy: object) -> Policy:
        if not isinstance(policy, dict) or policy.keys() != allowed.keys():
            raise ValueError("Policy must specify every executable option")
        for name, value in policy.items():
            if not any(type(value) is type(choice) and value == choice for choice in allowed[name]):
                raise ValueError(f"Invalid policy option {name}")
        return policy

    def canonical(policy: Policy) -> Policy:
        channels = _CHANNELS.get(policy.get("ranker"))
        if channels and len(channels) == 1 and "fusion" in allowed:
            return {**policy, "fusion": base["fusion"]}
        return policy

    seed_policy = canonical(validate(dict(base)))
    rng = random.Random(seed)
    options = [
        dict(zip(allowed, values, strict=True)) for values in itertools.product(*allowed.values())
    ]
    rng.shuffle(options)
    ordered_options = {_policy_key(canonical(policy)): canonical(policy) for policy in options}
    limit = min(attempts, len(ordered_options))
    reports: dict[str, dict] = {}
    proposals: list[dict] = []
    cells: tuple[Cell, ...] = ()

    def measure(policy: Policy) -> dict:
        nonlocal cells
        key = _policy_key(policy)
        if key not in reports:
            if len(reports) >= limit:
                raise RuntimeError("GEPA attempted to exceed its distinct evaluation budget")
            report = _report(evaluate(dict(policy)))
            current = tuple((row["dataset"], row["task"]) for row in report["strata"])
            if cells and current != cells:
                raise ValueError("Every policy must use the same training strata")
            cells = current
            reports[key] = report
        return reports[key]

    class Adapter:
        propose_new_texts = None

        def evaluate(self, batch, candidate, capture_traces=False):
            report = measure(validate(json.loads(candidate["policy"])))
            scores = {(row["dataset"], row["task"]): row for row in report["strata"]}
            outputs = [scores[cell] for cell in batch]
            return EvaluationBatch(
                outputs, [row["fitness"] for row in outputs], outputs if capture_traces else None
            )

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {"policy": eval_batch.trajectories}

    def propose(candidate, reflective_dataset, components_to_update):
        parent = json.loads(candidate["policy"])
        feedback = sorted(
            reflective_dataset["policy"], key=lambda row: (row["dataset"], row["task"])
        )
        index = len(proposals)
        coverage_step = index % 3 == 2
        axes = tuple(axis for axis in _priority_axes(feedback) if axis in allowed)
        if coverage_step:
            axes = tuple(rng.sample(list(allowed), len(allowed)))
        admission_order = {axis: position for position, axis in enumerate(axes)}
        seen = [ordered_options[key] for key in reports]

        def mutation_priority(policy: Policy) -> tuple:
            changed = [axis for axis in allowed if policy[axis] != parent[axis]]
            channels = _CHANNELS.get(policy.get("ranker"))
            if channels and len(channels) == 1 and "fusion" in changed:
                changed.remove("fusion")
            exposure = sum(
                sum(previous[axis] == policy[axis] for previous in seen) for axis in changed
            )
            positions = [admission_order.get(axis, len(axes)) for axis in changed]
            target_distance = 2 if index % 4 == 3 else 1
            distance = abs(len(changed) - target_distance)
            if coverage_step:
                return distance, exposure, min(positions), sum(positions)
            return distance, min(positions), exposure, sum(positions)

        local = min(
            (policy for key, policy in ordered_options.items() if key not in reports),
            key=mutation_priority,
        )
        selected = local
        trace = {
            "parent": parent,
            "local_proposal": local,
            "source": "local",
            "preferred_axes": list(axes),
            "explores_underused_choices": coverage_step,
        }
        if teacher is not None and index % 8 == 0:
            response = teacher(
                {
                    "parent": dict(parent),
                    "training_feedback": [dict(row) for row in feedback],
                    "allowed_values": {name: list(choices) for name, choices in allowed.items()},
                    "local_proposal": dict(local),
                    "attempt": index + 1,
                }
            )
            try:
                if isinstance(response, str):
                    if len(response) > 2048:
                        raise ValueError("Proposal JSON is too large")
                    response = json.loads(response, object_pairs_hook=_unique_keys)
                revised = canonical(validate(response))
            except (ValueError, RecursionError):
                trace["teacher_status"] = "invalid"
            else:
                if _policy_key(revised) in reports:
                    trace["teacher_status"] = "duplicate"
                else:
                    selected = dict(revised)
                    trace["source"] = "teacher"
                    trace["teacher_status"] = "accepted"
        trace["candidate"] = selected
        proposals.append(trace)
        return {"policy": _policy_key(selected)}

    class PreserveTradeoffs:
        def should_accept(self, proposal, state) -> bool:
            return any(
                new >= old
                for old, new in zip(
                    proposal.subsample_scores_before, proposal.subsample_scores_after, strict=True
                )
            )

    measure(seed_policy)
    result = None
    if limit > 1:
        result = optimize(
            seed_candidate={"policy": _policy_key(seed_policy)},
            trainset=list(cells),
            valset=list(cells),
            adapter=Adapter(),
            custom_candidate_proposer=propose,
            candidate_selection_strategy="pareto",
            frontier_type="instance",
            reflection_minibatch_size=len(cells),
            max_metric_calls=len(cells) * (1 + 3 * (limit - 1)),
            stop_callbacks=lambda state: len(reports) >= limit,
            acceptance_criterion=PreserveTradeoffs(),
            skip_perfect_score=False,
            track_best_outputs=False,
            logger=_QuietLogger(),
            seed=seed,
        )
    if len(reports) != limit:
        raise RuntimeError("GEPA stopped before using its distinct policy evaluation budget")

    admitted = (
        {entry["policy"] for entry in result.candidates} if result else {_policy_key(seed_policy)}
    )
    for proposal in proposals:
        key = _policy_key(proposal["candidate"])
        proposal["fitness"] = reports[key]["fitness"]
        proposal["admitted"] = key in admitted
    winner = max(reports, key=lambda key: reports[key]["fitness"])
    return {
        "method": "gepa",
        "gepa_version": metadata.version("gepa"),
        "seed": seed,
        "winner": json.loads(winner),
        "winner_fitness": reports[winner]["fitness"],
        "distinct_evaluations": len(reports),
        "metric_calls": result.total_metric_calls if result else 0,
        "train_strata_frontier": [
            {
                "dataset": dataset,
                "task": task,
                "candidates": [
                    json.loads(result.candidates[index]["policy"])
                    for index in sorted(result.per_val_instance_best_candidates[cell_index])
                ]
                if result
                else [seed_policy],
            }
            for cell_index, (dataset, task) in enumerate(cells)
        ],
        "proposals": proposals,
        "training_candidates": [
            {"candidate": json.loads(key), **report} for key, report in reports.items()
        ],
    }
