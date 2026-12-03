"""Compare two frozen retrieval winners from campaign result.json artifacts.

Run `python -m gluomem_bench.optimization.confirmation LEFT RIGHT` for a paired
development comparison. Add `--sealed` for the one-shot comparison. The sealed
cohort is claimed atomically in the canonical campaign ledger before scoring,
including when scoring later fails. Each comparison emits aggregate JSON to stdout.
A hard-gate failure exits 2. For an externally authored fixture, give the
same --workload-dir used by your retrieval campaign.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from .campaign import DEFAULT_LEDGER
from .discovery_loop import parse_policy, policy_parameters
from .evaluation import (
    GATES,
    WORKLOAD_VERSION,
    EvaluationCase,
    RetrievalPolicy,
    evaluate_candidate,
    fixture_root,
    load_workload,
    run_candidate,
    stress_input,
    use_workload,
)

MIN_FAMILIES = 10
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 7


def _unique_object(items: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Artifact contains duplicate JSON properties")
    return obj


def _read_winner(path: Path) -> tuple[RetrievalPolicy, str]:
    raw = path.read_bytes()
    try:
        artifact = json.loads(raw, object_pairs_hook=_unique_object)
        values = artifact["search"]["winner"]["policy"]
        defaults = asdict(RetrievalPolicy())
        mutable = policy_parameters(RetrievalPolicy())
        if not isinstance(values, dict) or values.keys() != defaults.keys():
            raise ValueError("Frozen winner has an incomplete retrieval policy")
        for key in defaults.keys() - mutable.keys():
            if type(values[key]) is not bool or values[key] != defaults[key]:
                raise ValueError(f"Frozen winner altered evaluator guard {key}")
        policy = parse_policy(json.dumps({key: values[key] for key in mutable}))
        if asdict(policy) != values:
            raise ValueError("Frozen winner policy is not in canonical form")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid retrieval winner artifact {path}: {error}") from error
    return policy, hashlib.sha256(raw).hexdigest()


def _cohort_fingerprint(split: str) -> str:
    root = fixture_root()
    content = [
        json.loads(root.joinpath(f"{split}_{part}.json").read_text(encoding="utf-8"))
        for part in ("inputs", "expected")
    ]
    serialized = json.dumps(content, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(serialized).hexdigest()


def _claim_sealed(
    ledger: Path,
    cohort: str,
    left: str,
    right: str,
) -> None:
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS retrieval_confirmation_claims (
                cohort_sha256 TEXT PRIMARY KEY,
                left_result_sha256 TEXT NOT NULL,
                right_result_sha256 TEXT NOT NULL,
                claimed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        try:
            db.execute(
                """INSERT INTO retrieval_confirmation_claims
                    (cohort_sha256, left_result_sha256, right_result_sha256)
                    VALUES (?, ?, ?)""",
                (cohort, left, right),
            )
        except sqlite3.IntegrityError as error:
            raise ValueError("Sealed cohort already claimed in the canonical ledger") from error


def _interval(values: tuple[float, ...]) -> tuple[float, float]:
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_DRAWS))
    lo = math.floor(0.025 * (len(means) - 1))
    hi = math.ceil(0.975 * (len(means) - 1))
    return means[lo], means[hi]


def _compare_lane(
    cases: tuple[EvaluationCase, ...],
    left: RetrievalPolicy,
    right: RetrievalPolicy,
    *,
    stress: bool,
) -> dict:
    left_groups: dict[str, list[float]] = defaultdict(list)
    right_groups: dict[str, list[float]] = defaultdict(list)
    left_gates: Counter[str] = Counter()
    right_gates: Counter[str] = Counter()

    for case in cases:
        if stress:
            case = replace(case, input=stress_input(case.input))
        left_score = evaluate_candidate(case, run_candidate(case.input, left))
        right_score = evaluate_candidate(case, run_candidate(case.input, right))
        left_groups[case.family].append(left_score.objectives["task_success"])
        right_groups[case.family].append(right_score.objectives["task_success"])
        left_gates.update(left_score.gates)
        right_gates.update(right_score.gates)

    families = sorted(left_groups)
    left_means = tuple(mean(left_groups[family]) for family in families)
    right_means = tuple(mean(right_groups[family]) for family in families)
    deltas = tuple(b - a for a, b in zip(left_means, right_means, strict=True))
    return {
        "left_family_macro_task_success": mean(left_means),
        "right_family_macro_task_success": mean(right_means),
        "delta_right_minus_left": mean(deltas),
        "paired_family_bootstrap_95": _interval(deltas),
        "left_gates": {gate: left_gates[gate] for gate in GATES},
        "right_gates": {gate: right_gates[gate] for gate in GATES},
    }


def compare_winners(left_path: Path, right_path: Path, *, sealed: bool = False) -> dict:
    """Evaluate an artifact pair against the same requests and variants."""
    left, left_hash = _read_winner(left_path)
    right, right_hash = _read_winner(right_path)
    split = "sealed" if sealed else "dev"
    cohort = _cohort_fingerprint(split)
    if sealed:
        _claim_sealed(DEFAULT_LEDGER, cohort, left_hash, right_hash)
    cases = load_workload(split)
    lanes = {
        "ordinary": _compare_lane(cases, left, right, stress=False),
        "stress": _compare_lane(cases, left, right, stress=True),
    }
    family_count = len({case.family for case in cases})
    gates_passed = all(
        not any(lane[side].values())
        for lane in lanes.values()
        for side in ("left_gates", "right_gates")
    )
    sufficient_families = family_count >= MIN_FAMILIES
    if not gates_passed:
        status = "rejected_hard_gate"
    elif not sufficient_families:
        status = "insufficient_families"
    else:
        status = "comparison_complete"
    return {
        "status": status,
        "split": split,
        "workload_version": WORKLOAD_VERSION,
        "cohort_sha256": cohort,
        "left_result_sha256": left_hash,
        "right_result_sha256": right_hash,
        "case_count": len(cases),
        "family_count": family_count,
        "minimum_families": MIN_FAMILIES,
        "sufficient_families": sufficient_families,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "lanes": lanes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="First retrieval campaign result.json")
    parser.add_argument("right", type=Path, help="Second retrieval campaign result.json")
    parser.add_argument(
        "--sealed", action="store_true", help="Claim and evaluate the sealed cohort"
    )
    parser.add_argument("--workload-dir", type=Path, help="External fixture directory")
    args = parser.parse_args()
    try:
        with use_workload(args.workload_dir):
            report = compare_winners(args.left, args.right, sealed=args.sealed)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    if report["status"] == "rejected_hard_gate":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
