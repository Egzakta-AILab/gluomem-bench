"""Train retrieval policies with the pinned SkyDiscover AdaEvolve archive."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import uuid
from collections.abc import Callable, Sequence
from importlib import metadata
from itertools import count, product
from pathlib import Path
from types import SimpleNamespace

from .discovery_loop import SKYDISCOVER_COMMIT, SKYDISCOVER_REQUIREMENT

Policy = dict[str, object]
Space = dict[str, Sequence]
Score = Callable[[Policy], dict]
Teacher = Callable[[Policy, dict], Policy | None]
Validator = Callable[[Policy], bool]
BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = (
    BENCH_ROOT.parent
    / "tmp"
    / "skydiscover-venv"
    / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
)


def _key(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


class _Domain:
    def __init__(self, base: Policy, space: Space) -> None:
        if not space or not space.keys() <= base.keys():
            raise ValueError("The space must enumerate fields in the seed policy")
        self.base = base
        self.options = {
            field: dict.fromkeys(_key(value) for value in options)
            for field, options in sorted(space.items())
        }
        if not self.allows(base):
            raise ValueError("The seed policy must belong to the search space")

    def allows(self, policy: object) -> bool:
        return (
            isinstance(policy, dict)
            and policy.keys() == self.base.keys()
            and all(_key(policy[field]) in options for field, options in self.options.items())
            and all(
                _key(policy[field]) == _key(value)
                for field, value in self.base.items()
                if field not in self.options
            )
        )

    def alternatives(self, policy: Policy) -> dict[str, list]:
        return {
            field: [json.loads(value) for value in options if value != _key(policy[field])]
            for field, options in self.options.items()
            if len(options) > 1
        }

    def enumerate(self):
        for values in product(*self.options.values()):
            yield self.base | dict(zip(self.options, map(json.loads, values), strict=True))


def search(
    base: Policy,
    space: Space,
    evaluate: Score,
    *,
    attempts: int,
    seed: int,
    teacher: Teacher | None = None,
    python: str | Path = DEFAULT_PYTHON,
    validate: Validator | None = None,
) -> dict:
    """Evaluate exactly `attempts` distinct policies, counting the initial policy.

    Each entry in `space` enumerates the legal JSON values for one mutable field.
    Other fields stay at their seed values. The optional predicate enforces
    constraints across multiple fields. The teacher can propose full policies
    using aggregate training feedback.
    """
    from .multitask_optimizers import _validated_score

    if attempts < 1:
        raise ValueError("Search requires at least one evaluation")
    domain = _Domain(base, space)
    if validate is not None and not validate(base):
        raise ValueError("The seed policy violates the policy constraints")
    command = [
        str(Path(python).resolve()),
        "-m",
        "gluomem_bench.optimization.scaled_ada",
        "_worker",
    ]
    cells: tuple[tuple[str, str], ...] = ()
    # SkyDiscover samples from set-backed islands. Keep their traversal stable across worker
    # processes while the search seed controls the optimizer's random choices.
    worker_env = os.environ | {"PYTHONHASHSEED": "0"}
    with subprocess.Popen(
        command,
        cwd=BENCH_ROOT,
        env=worker_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ) as child:
        assert child.stdin is not None and child.stdout is not None

        def send(value: object) -> None:
            print(_key(value), file=child.stdin, flush=True)

        try:
            send(
                {
                    "base": base,
                    "space": space,
                    "attempts": attempts,
                    "seed": seed,
                    "teacher": teacher is not None,
                    "validate": validate is not None,
                }
            )
            for line in child.stdout:
                message = json.loads(line)
                if "result" in message:
                    if child.wait() != 0:
                        raise RuntimeError("AdaEvolve worker failed after sending its result")
                    return message["result"]
                if "error" in message:
                    raise RuntimeError(message["error"])
                policy = message["policy"]
                match message["request"]:
                    case "evaluate":
                        if not domain.allows(policy):
                            raise ValueError("AdaEvolve attempted to score an invalid policy")
                        report = _validated_score(evaluate(policy))
                        current = tuple((row["dataset"], row["task"]) for row in report["strata"])
                        if cells and cells != current:
                            raise ValueError("Every policy must use the same training strata")
                        cells = current
                        send(report)
                    case "teacher":
                        assert teacher is not None
                        proposal = teacher(policy, message["feedback"])
                        try:
                            _key(proposal)
                        except (ValueError, TypeError, RecursionError):
                            proposal = None
                        send(proposal)
                    case "validate":
                        assert validate is not None
                        send(bool(validate(policy)))
                    case _:
                        raise RuntimeError("Unknown AdaEvolve worker request")
            raise RuntimeError(f"AdaEvolve worker returned no result ({child.wait()})")
        finally:
            if child.poll() is None:
                child.terminate()


def _mutate(
    parent: Policy, donor: Policy | None, domain: _Domain, rng: random.Random, phase: str
) -> Policy:
    alternatives = domain.alternatives(parent)
    fields = list(alternatives)
    width = {
        "exploration": (3, 7),
        "exploitation": (1, 3),
        "balanced": (2, 5),
    }[phase]
    count = min(len(fields), rng.randint(*width))
    inherited = [
        field for field in fields if donor is not None and _key(donor[field]) != _key(parent[field])
    ]
    changed = rng.sample(inherited, min(len(inherited), max(1, count // 2), count))
    policy = parent.copy()
    if donor is not None:
        policy.update({field: donor[field] for field in changed})
    remaining = [field for field in fields if field not in changed]
    for field in rng.sample(remaining, count - len(changed)):
        policy[field] = rng.choice(alternatives[field])
    return policy


def _worker(base, space, attempts, seed, teacher, validate, rpc) -> dict:
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("AdaEvolve search requires its separate Python 3.13 environment")
    installed = metadata.distribution("skydiscover")
    provenance = json.loads(installed.read_text("direct_url.json") or "{}")
    if provenance.get("vcs_info", {}).get("commit_id") != SKYDISCOVER_COMMIT:
        raise RuntimeError(f"Install the pinned SkyDiscover dependency: {SKYDISCOVER_REQUIREMENT}")
    from skydiscover.optimize.config import AdaEvolveDatabaseConfig
    from skydiscover.optimize.search.adaevolve import database as ada_database
    from skydiscover.optimize.search.base_database import Program

    domain = _Domain(base, space)
    rng = random.Random(seed)
    initial = rpc("evaluate", base)
    objectives = [f"stratum_{i}" for i in range(len(initial["strata"]))]
    # Migrant IDs enter SkyDiscover's set-backed populations and can affect seeded sampling.
    # Supply stable IDs to that module in this dedicated worker without modifying stdlib UUIDs.
    id_sequence = count()
    ada_database.uuid = SimpleNamespace(
        uuid4=lambda: uuid.uuid5(uuid.NAMESPACE_OID, f"scaled-ada:{seed}:{next(id_sequence)}")
    )
    database = ada_database.AdaEvolveDatabase(
        "scaled-retrieval-policy",
        AdaEvolveDatabaseConfig(
            random_seed=seed,
            log_prompts=False,
            use_paradigm_breakthrough=False,
            population_size=12,
            migration_interval=8,
            migration_count=2,
            fitness_key="fitness",
            pareto_objectives=["fitness", *objectives],
        ),
    )
    evaluations = [{"id": "seed", "policy": base, "operator": "seed", **initial}]
    measured = {_key(base): evaluations[0]}
    remaining = domain.enumerate()

    def metrics(report: dict) -> dict:
        return {"fitness": report["fitness"]} | {
            label: row["fitness"] for label, row in zip(objectives, report["strata"], strict=True)
        }

    for island in range(database.num_islands):
        database.add(
            Program(
                id=f"seed-{island}", solution=_key(base), language="json", metrics=metrics(initial)
            ),
            iteration=0,
            target_island=island,
        )

    def fresh(policy: object) -> bool:
        return (
            domain.allows(policy)
            and _key(policy) not in measured
            and (not validate or rpc("validate", policy))
        )

    for iteration in range(1, attempts):
        island = database.current_island
        parents, context = database.sample(num_context_programs=4)
        parent = next(iter(parents.values()))
        phase = database._last_sampling_mode
        policy = json.loads(parent.solution)
        report = measured[parent.solution]
        context_solutions = [
            entry.solution
            for entries in context.values()
            for entry in entries
            if entry.solution != parent.solution
        ]
        weak = min(report["strata"], key=lambda row: row["fitness"])
        cell = (weak["dataset"], weak["task"])
        cell_index = next(
            index
            for index, row in enumerate(report["strata"])
            if (row["dataset"], row["task"]) == cell
        )
        donor_key = max(
            dict.fromkeys(context_solutions),
            key=lambda key: measured[key]["strata"][cell_index]["fitness"],
            default=None,
        )
        donor = json.loads(donor_key) if donor_key else None
        proposal = None
        teacher_status = "skipped"
        if teacher and (iteration == 1 or iteration % 4 == 0):
            response = rpc(
                "teacher",
                policy,
                feedback={
                    "fitness": report["fitness"],
                    "strata": report["strata"],
                    "island": island,
                    "phase": phase,
                    "iteration": iteration,
                    "weakest_stratum": weak,
                },
            )
            teacher_status = "rejected"
            if fresh(response):
                proposal = response
                teacher_status = "accepted"
        operator = "teacher"
        if proposal is None:
            for _ in range(64):
                if donor is None or rng.random() >= 0.6:
                    proposal = _mutate(policy, None, domain, rng, phase)
                    operator = "mutation"
                else:
                    proposal = _mutate(policy, donor, domain, rng, phase)
                    operator = "crossover"
                if fresh(proposal):
                    break
            else:
                proposal = next((candidate for candidate in remaining if fresh(candidate)), None)
                operator = "enumeration"
        if proposal is None:
            raise ValueError(f"Search space exhausted after {len(evaluations)} distinct policies")
        solution = _key(proposal)
        report = rpc("evaluate", proposal)
        trial = {
            "id": f"trial-{iteration}",
            "policy": proposal,
            "island": island,
            "phase": phase,
            "operator": operator,
            "parent": measured[parent.solution]["id"],
            "donor": measured[donor_key]["id"] if operator == "crossover" else None,
            "changed": sorted(
                field for field in policy if _key(policy[field]) != _key(proposal[field])
            ),
            "teacher": teacher_status,
            **report,
        }
        evaluations.append(trial)
        measured[solution] = trial
        database.add(
            Program(
                id=trial["id"],
                solution=solution,
                language="json",
                parent_id=parent.id,
                generation=parent.generation + 1,
                metrics=metrics(report),
            ),
            iteration=iteration,
            parent_id=parent.id,
        )
        database.end_iteration(iteration)

    winner = max(evaluations, key=lambda trial: trial["fitness"])
    return {
        "method": "adaevolve",
        "seed": seed,
        "attempts": attempts,
        "skydiscover": {"version": installed.version, "commit": SKYDISCOVER_COMMIT},
        "python": ".".join(map(str, sys.version_info[:3])),
        "winner": winner["policy"],
        "winner_id": winner["id"],
        "winner_fitness": winner["fitness"],
        "archive": database.get_stats(),
        "archive_members": [
            [measured[entry.solution]["id"] for entry in database.get_island_population(island)]
            for island in range(database.num_islands)
        ],
        "evaluations": evaluations,
    }


if __name__ == "__main__":
    if sys.argv[1:] != ["_worker"]:
        raise SystemExit("Use search from the training orchestration process")
    # Reserve stdout for RPC, including when dependencies print diagnostics at import.
    import contextlib

    _protocol_stdout = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):

        def _rpc(request: str, policy: Policy, **fields):
            print(
                _key({"request": request, "policy": policy, **fields}),
                file=_protocol_stdout,
                flush=True,
            )
            return json.loads(sys.stdin.readline())

        try:
            _result = {"result": _worker(**json.loads(sys.stdin.readline()), rpc=_rpc)}
        except (RuntimeError, ValueError, metadata.PackageNotFoundError) as error:
            _result = {"error": str(error)}
    print(_key(_result), flush=True)
