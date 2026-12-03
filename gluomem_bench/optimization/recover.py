"""Recover a frozen retrieval winner from a committed prefix of trial traces.

Pass the interrupted campaign directory and --out with a fresh JSON filename.
For an external fixture, use the same --workload-dir as the campaign. Recovery
verifies source and train fixture hashes, then replays both train lanes offline.
The artifact is explicitly partial and does not include development results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

from .campaign import serial
from .confirmation import _unique_object
from .discovery_loop import MANUAL_BASELINE, _score, parse_policy, policy_parameters
from .evaluation import fixture_root, use_workload

_TRAIN_FILES = ("manifest.json", "train_inputs.json", "train_expected.json")
_SCORE_FILES = ("evaluation.py", "discovery_loop.py")
_LATENCY_KEYS = {"latency_ms", "latency_p95_ms"}


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _check_fingerprints(manifest: dict) -> None:
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict):
        raise ValueError("Manifest has no input and source fingerprints")
    rooted = fixture_root()
    source = Path(__file__).resolve().parent
    required = {
        **{name: rooted.joinpath(name).read_bytes() for name in _TRAIN_FILES},
        **{name: (source / name).read_bytes() for name in _SCORE_FILES},
    }
    for name, content in required.items():
        recorded = [
            digest
            for path, digest in hashes.items()
            if PurePosixPath(path.replace("\\", "/")).name == name
        ]
        if recorded != [_digest(content)]:
            raise ValueError(f"Fingerprint mismatch or ambiguity for {name}")


def _committed_trials(raw: bytes, attempts: int) -> tuple[list[dict], bool]:
    records = []
    lines = raw.split(b"\n")
    # The campaign appends a newline only after a complete JSON object.
    for number, line in enumerate(lines[:-1], start=1):
        try:
            record = json.loads(line, object_pairs_hook=_unique_object)
        except (UnicodeError, ValueError) as error:
            raise ValueError(f"Invalid committed trial at line {number}") from error
        if (
            not isinstance(record, dict)
            or type(record.get("iteration")) is not int
            or record["iteration"] != number
            or number > attempts
            or record.get("status") not in ("evaluated", "invalid", "duplicate")
        ):
            raise ValueError(f"Invalid committed trial at line {number}")
        records.append(record)
    return records, bool(lines[-1])


def _verified_trial(record: dict):
    iteration = record["iteration"]
    try:
        candidate = record["candidate"]
        policy = parse_policy(json.dumps(candidate))
        if policy_parameters(policy) != candidate:
            raise ValueError("noncanonical policy")
        replay = _score(policy)
        logged_fitness = record["fitness"]
        if type(logged_fitness) not in (float, int) or not math.isclose(
            logged_fitness, replay.fitness, rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError("fitness mismatch")
        if record["gate_counts"] != {
            "ordinary": replay.ordinary.gate_counts,
            "stress": replay.stress.gate_counts,
        }:
            raise ValueError("gate mismatch")
        metrics_by_lane = record["objectives"]
        if set(metrics_by_lane) != {"ordinary", "stress"}:
            raise ValueError("missing or unexpected evaluation lane")
        for lane, expected in (("ordinary", replay.ordinary), ("stress", replay.stress)):
            logged = metrics_by_lane[lane]
            deterministic = {
                key: value for key, value in expected.objectives.items() if key not in _LATENCY_KEYS
            }
            if not isinstance(logged, dict) or set(logged) != set(expected.objectives):
                raise ValueError(f"{lane} objectives are incomplete")
            for key, value in deterministic.items():
                if type(logged[key]) not in (float, int) or not math.isclose(
                    logged[key], value, rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"{lane} objective mismatch for {key}")
        return replay
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Committed trial {iteration} cannot be verified: {error}") from error


def recover_retrieval(directory: Path) -> dict:
    """Replay committed training trials with the active workload and keep the incumbent on ties."""
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes, object_pairs_hook=_unique_object)
    if not isinstance(manifest, dict) or manifest.get("stage") not in ("sweep", "discovery"):
        raise ValueError("Expected a retrieval campaign manifest")
    attempts = manifest.get("attempts")
    seed = manifest.get("seed")
    if type(attempts) is not int or attempts < 0 or type(seed) is not int:
        raise ValueError("Manifest does not declare valid attempts and seed")
    if (directory / "result.json").exists():
        raise ValueError("Campaign already has a result.json")
    _check_fingerprints(manifest)
    trace = (directory / "evaluations.jsonl").read_bytes()
    records, tail_ignored = _committed_trials(trace, attempts)

    incumbent = _score(MANUAL_BASELINE)
    winner = incumbent if incumbent.passed_gates else None
    selected_iteration = None
    checked = 0
    eligible = 0
    for record in records:
        if record["status"] != "evaluated":
            continue
        candidate = _verified_trial(record)
        checked += 1
        if candidate.passed_gates:
            eligible += 1
            if winner is None or candidate.fitness > winner.fitness:
                winner = candidate
                selected_iteration = record["iteration"]
    if winner is None:
        raise ValueError("No committed candidate or manual baseline passed both training lanes")

    return {
        "partial": True,
        "recovery": {
            "source_manifest_sha256": _digest(manifest_bytes),
            "source_trace_snapshot_sha256": _digest(trace),
            "committed_trace_rows": len(records),
            "verified_evaluations": checked,
            "gate_passing_evaluations": eligible,
            "ignored_unterminated_tail": tail_ignored,
            "planned_attempts": attempts,
            "selected_iteration": selected_iteration,
            "selected_from": "manual_baseline" if selected_iteration is None else "trace",
        },
        "search": {
            "method": "sweep" if manifest["stage"] == "sweep" else "adaevolve",
            "seed": seed,
            "baseline": incumbent,
            "winner": winner,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Interrupted campaign directory")
    parser.add_argument("--out", type=Path, required=True, help="Fresh partial result JSON")
    parser.add_argument("--workload-dir", type=Path, help="External fixture directory")
    args = parser.parse_args()
    try:
        if args.out.resolve() == (args.directory.resolve() / "result.json"):
            raise ValueError("Use a distinct filename for the partial result")
        if args.out.exists():
            raise FileExistsError(f"Output already exists: {args.out}")
        with use_workload(args.workload_dir):
            result = recover_retrieval(args.directory)
        encoded = json.dumps(result, default=serial, indent=2) + "\n"
        with args.out.open("x", encoding="utf-8") as target:
            target.write(encoded)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
