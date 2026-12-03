"""Bounded joint search over answer instructions and a retrieval program."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib import import_module, metadata
from pathlib import Path
from typing import Literal

from .discovery_loop import SKYDISCOVER_COMMIT, SKYDISCOVER_REQUIREMENT
from .multitask_search import Program, _QuietLogger

MAX_INSTRUCTIONS = 2400
MAX_PROPOSALS = 3
MAX_OUTPUT_TOKENS = 1000


@dataclass(frozen=True)
class JointCandidate:
    instructions: str
    program: Program

    def encode(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def decode(cls, text: str) -> JointCandidate:
        if len(text) > 20_000:
            raise ValueError("Joint candidate JSON is too large")
        value = json.loads(text, object_pairs_hook=_unique_keys)
        if not isinstance(value, dict) or set(value) != {"instructions", "program"}:
            raise ValueError("Joint candidate needs instructions and program")
        instructions = value["instructions"]
        if (
            type(instructions) is not str
            or not instructions.strip()
            or len(instructions) > MAX_INSTRUCTIONS
            or any(ord(char) < 32 and char not in "\n\t" for char in instructions)
        ):
            raise ValueError("Invalid candidate instructions")
        program = Program.decode(json.dumps(value["program"], sort_keys=True))
        return cls(instructions.strip(), program)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    decoded = dict(pairs)
    if len(decoded) != len(pairs):
        raise ValueError("JSON object keys must be unique")
    return decoded


Score = Callable[[JointCandidate], dict]
Teacher = Callable[..., str]
Cell = tuple[str, str]


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("Fitness must be finite and between zero and one")
    return float(value)


def _validated_score(report: dict) -> dict:
    fitness = _number(report["fitness"])
    strata = []
    seen: set[Cell] = set()
    for cell in report["strata"]:
        key = (cell["dataset"], cell["task"])
        if any(type(field) is not str or not field or len(field) > 128 for field in key):
            raise ValueError("Cells require bounded dataset and task names")
        if key in seen:
            raise ValueError("Duplicate training cell")
        seen.add(key)
        metrics = {
            field: value
            for field, value in cell.items()
            if field not in ("dataset", "task", "fitness")
            and type(value) in (int, float)
            and math.isfinite(value)
        }
        if isinstance(failures := cell.get("failures"), dict):
            metrics["failures"] = {
                name: count
                for name, count in failures.items()
                if type(name) is str and len(name) <= 64 and type(count) is int and count >= 0
            }
        strata.append(
            {"dataset": key[0], "task": key[1], "fitness": _number(cell["fitness"]), **metrics}
        )
    if not strata:
        raise ValueError("Joint selection requires positive training cells")
    return {"fitness": fitness, "strata": sorted(strata, key=lambda c: (c["dataset"], c["task"]))}


class _Search:
    def __init__(
        self, score: Score, teacher: Teacher, attempts: int, max_output_tokens: int
    ) -> None:
        self.score = score
        self.teacher = teacher
        self.attempts = attempts
        self.max_output_tokens = max_output_tokens
        self.scores: dict[JointCandidate, dict] = {}
        self.proposals: list[dict] = []
        self.cells: tuple[Cell, ...] = ()
        self.failure: Exception | None = None

    def measure(self, candidate: JointCandidate) -> dict:
        if self.failure is not None:
            raise self.failure
        if candidate not in self.scores:
            try:
                report = _validated_score(self.score(candidate))
                cells = tuple((row["dataset"], row["task"]) for row in report["strata"])
                if self.cells and self.cells != cells:
                    raise ValueError("Every candidate must use the same training cells")
            except Exception as error:
                self.failure = error
                raise
            self.cells = cells
            self.scores[candidate] = report
        return self.scores[candidate]

    def propose(self, parent: JointCandidate, feedback: list[dict]) -> JointCandidate | None:
        if self.failure is not None:
            raise self.failure
        if len(self.proposals) >= self.attempts:
            return None
        trace = {"parent": asdict(parent), "status": "requested"}
        self.proposals.append(trace)
        parent_report = self.measure(parent)
        messages = [
            {
                "role": "system",
                "content": (
                    "Propose one memory reader and retrieval policy from aggregate training "
                    "feedback. Return a bare JSON object with instructions (a nonempty instruction "
                    "string up to 2400 characters) and program (the four keys in the parent). "
                    "Use architecture turn with window 0, window or fusion with window 1 or 2, "
                    "neighbors 0 or 1, and pack rank or density. Window uses lexical relevance "
                    "over neighboring units. Fusion combines turn and window rankings. "
                    "Neighbor expansion adds adjacent source units after each hit. Both packing "
                    "modes obey a fixed byte budget. Optimize accuracy and grounded evidence "
                    "across tasks. Keep the answer and citation output contract supplied by the "
                    "runtime. The feedback is aggregate data."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "parent": asdict(parent),
                        "parent_fitness": parent_report["fitness"],
                        "training_feedback": feedback,
                        "attempt": len(self.proposals),
                    },
                    ensure_ascii=False,
                ),
            },
        ]
        try:
            raw = self.teacher(messages, max_output_tokens=self.max_output_tokens).strip()
        except Exception as error:
            trace["status"] = "teacher_error"
            self.failure = error
            raise
        try:
            candidate = JointCandidate.decode(raw)
        except (ValueError, RecursionError):
            trace["status"] = "invalid"
            return None
        trace["candidate"] = asdict(candidate)
        if candidate in self.scores:
            trace["status"] = "duplicate"
            return None
        trace["status"] = "proposed"
        return candidate


def _gepa(search: _Search, initial: JointCandidate, seed: int) -> dict:
    from gepa import optimize
    from gepa.core.adapter import EvaluationBatch
    from gepa.core.state import GEPAState

    class Adapter:
        propose_new_texts = None

        def evaluate(self, batch, candidate, capture_traces=False):
            report = search.measure(JointCandidate.decode(candidate["joint"]))
            strata = {(row["dataset"], row["task"]): row for row in report["strata"]}
            outputs = [strata[cell] for cell in batch]
            return EvaluationBatch(
                outputs, [row["fitness"] for row in outputs], outputs if capture_traces else None
            )

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {"joint": eval_batch.trajectories}

    def propose(candidate, reflective_dataset, components_to_update):
        revised = search.propose(
            JointCandidate.decode(candidate["joint"]), reflective_dataset["joint"]
        )
        return {"joint": revised.encode()} if revised is not None else {}

    def stop(gepa_state: GEPAState) -> bool:
        return search.failure is not None or len(search.proposals) >= search.attempts

    cells = list(search.cells)
    result = optimize(
        seed_candidate={"joint": initial.encode()},
        trainset=cells,
        valset=cells,
        adapter=Adapter(),
        custom_candidate_proposer=propose,
        candidate_selection_strategy="pareto",
        reflection_minibatch_size=len(cells),
        max_metric_calls=len(cells) * (1 + 3 * search.attempts),
        stop_callbacks=stop,
        seed=seed,
        skip_perfect_score=False,
        track_best_outputs=False,
        logger=_QuietLogger(),
        use_merge=False,
    )
    if search.failure is not None:
        raise search.failure
    return {
        "metric_calls": result.total_metric_calls,
        "admitted": len(result.candidates) - 1,
        "optimizer_winner": asdict(
            JointCandidate.decode(result.candidates[result.best_idx]["joint"])
        ),
    }


def _adaevolve(
    initial: JointCandidate,
    attempts: int,
    seed: int,
    score: Score,
    propose: Callable[[JointCandidate, list[dict]], JointCandidate | None],
) -> dict:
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
    module = import_module("skydiscover.optimize.search.adaevolve.database")
    program_type = import_module("skydiscover.optimize.search.base_database").Program
    database = module.AdaEvolveDatabase(
        "joint-memory-reader",
        config.AdaEvolveDatabaseConfig(
            random_seed=seed,
            log_prompts=False,
            use_paradigm_breakthrough=False,
            fitness_key="fitness",
        ),
    )
    initial_score = score(initial)
    for island in range(database.num_islands):
        database.add(
            program_type(
                id=f"seed-{island}",
                solution=initial.encode(),
                language="json",
                metrics={"fitness": initial_score["fitness"]},
            ),
            iteration=0,
            target_island=island,
        )
    admitted: list[tuple[float, JointCandidate]] = []
    for iteration in range(1, attempts + 1):
        parents, _ = database.sample(num_context_programs=3)
        parent = next(iter(parents.values()))
        policy = JointCandidate.decode(parent.solution)
        revision = propose(policy, score(policy)["strata"])
        if revision is not None:
            report = score(revision)
            admitted.append((_number(report["fitness"]), revision))
            database.add(
                program_type(
                    id=f"trial-{iteration}",
                    solution=revision.encode(),
                    language="json",
                    parent_id=parent.id,
                    generation=parent.generation + 1,
                    metrics={"fitness": report["fitness"]},
                ),
                iteration=iteration,
                parent_id=parent.id,
            )
        database.end_iteration(iteration)
    winner_fitness, winner = max(admitted, key=lambda row: row[0], default=(0.0, initial))
    return {
        "admitted": len(admitted),
        "optimizer_winner": asdict(
            winner if winner_fitness > initial_score["fitness"] else initial
        ),
    }


def _adaevolve_subprocess(
    search: _Search, initial: JointCandidate, seed: int, python: Path
) -> dict:
    command = [
        str(python.resolve()),
        "-m",
        "gluomem_bench.optimization.multitask_optimizers",
        "_worker",
        str(search.attempts),
        str(seed),
    ]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ) as child:
        assert child.stdin is not None and child.stdout is not None

        def send(value: object) -> None:
            print(json.dumps(value), file=child.stdin, flush=True)

        try:
            send(initial.encode())
            for line in child.stdout:
                message = json.loads(line)
                if "result" in message:
                    if child.wait() != 0:
                        raise RuntimeError("AdaEvolve worker failed after returning a result")
                    return message["result"]
                candidate = JointCandidate.decode(message["candidate"])
                if message["request"] == "score":
                    send(search.measure(candidate))
                else:
                    revised = search.propose(candidate, message["feedback"])
                    send(revised.encode() if revised is not None else None)
            raise RuntimeError(f"AdaEvolve worker returned no result ({child.wait()})")
        finally:
            if child.poll() is None:
                child.terminate()


def _worker(attempts: int, seed: int) -> None:
    def rpc(request: str, candidate: JointCandidate, **fields):
        print(
            json.dumps({"request": request, "candidate": candidate.encode(), **fields}), flush=True
        )
        return json.loads(sys.stdin.readline())

    def score(candidate: JointCandidate) -> dict:
        return rpc("score", candidate)

    def propose(candidate: JointCandidate, feedback: list[dict]) -> JointCandidate | None:
        if revision := rpc("propose", candidate, feedback=feedback):
            return JointCandidate.decode(revision)
        return None

    initial = JointCandidate.decode(json.loads(sys.stdin.readline()))
    result = _adaevolve(initial, attempts, seed, score, propose)
    print(json.dumps({"result": result}), flush=True)


def run_joint_optimizer(
    method: Literal["gepa", "adaevolve"],
    *,
    seed_candidate: JointCandidate,
    manual_candidate: JointCandidate,
    score: Score,
    teacher: Teacher,
    attempts: int = MAX_PROPOSALS,
    seed: int = 42,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    adaevolve_python: Path | None = None,
) -> tuple[JointCandidate, dict]:
    """Search training cells and return the best aggregate-scored candidate and receipt.

    The scorer owns inference, context caching and metering. Pass a shared scorer
    cache across optimizer runs to avoid repeating work on common controls.
    """
    if method not in ("gepa", "adaevolve"):
        raise ValueError("Unknown joint optimizer")
    if not 0 <= attempts <= MAX_PROPOSALS or max_output_tokens < 1:
        raise ValueError("Invalid optimizer proposal limits")

    search = _Search(score, teacher, attempts, max_output_tokens)
    initial = JointCandidate.decode(seed_candidate.encode())
    manual = JointCandidate.decode(manual_candidate.encode())
    search.measure(initial)
    search.measure(manual)
    if not attempts:
        trace = {"admitted": 0}
    elif method == "gepa":
        trace = _gepa(search, initial, seed)
    elif adaevolve_python is not None:
        trace = _adaevolve_subprocess(search, initial, seed, adaevolve_python)
    else:
        trace = _adaevolve(initial, attempts, seed, search.measure, search.propose)
    winner = max(search.scores, key=lambda candidate: search.scores[candidate]["fitness"])
    return winner, {
        "method": method,
        "seed": seed,
        "manual": asdict(manual),
        "proposal_calls": len(search.proposals),
        "proposals": search.proposals,
        "training_candidates": [
            {"candidate": asdict(candidate), **report}
            for candidate, report in search.scores.items()
        ],
        **trace,
    }


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "_worker":
        raise SystemExit("Use run_joint_optimizer from the training orchestration process")
    _worker(int(sys.argv[2]), int(sys.argv[3]))
