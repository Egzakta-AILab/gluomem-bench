"""Offline diagnostic for a frozen winner under synthetic history growth.

Run with a retrieval campaign result.json and --sizes 0,100,1000. Sizes are
additional records per search lane and per request. The dev labels stay fixed.
This probes the local lexical replay under controlled pressure. It estimates
neither natural-history quality nor production throughput or latency.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import blake2s
from pathlib import Path
from statistics import mean
from typing import Literal

from .confirmation import _read_winner
from .discovery_loop import MANUAL_BASELINE
from .evaluation import (
    GATES,
    CandidateOutput,
    CaseScore,
    EvaluationInput,
    Record,
    evaluate_candidate,
    load_workload,
    run_candidate,
)

Lane = Literal["unrelated", "topic_collisions", "guarded"]
LANES: tuple[Lane, ...] = ("unrelated", "topic_collisions", "guarded")
SEED = 20261202
IRRELEVANT = (
    "A basalt assay log lists a reference diffraction spectrum.",
    "The greenhouse inventory counts dormant hyacinth bulbs.",
    "A wood veneer catalogue includes a walnut finish sample.",
    "Archivists scanned a microfilm reel of almanac tables.",
    "A seed library log lists scarlet runner bean accessions.",
    "The workshop inventory counts left-handed spokeshaves.",
)
COLLISIONS = (
    "Below is a separate group's practice agenda",
    "A different team recorded their rehearsal version",
    "Another organizer used this wording for a parallel event",
    "For the archive, this is a separately staffed repeat event",
)
DETAILS = (
    "Rosa reserved Ash Annex",
    "Nico collected the silver binder",
    "Faye handled signage at No. 4",
    "Tess took attendance at Reed House",
    "Joon returned the equipment to Spruce Hall",
)


def _digest(*parts: str) -> str:
    return blake2s("\x00".join(parts).encode(), digest_size=12).hexdigest()


def grow_history(
    data: EvaluationInput, lane: Lane, size: int
) -> tuple[EvaluationInput, frozenset[str]]:
    """Append a deterministic prefix of synthetic records using no grading labels."""
    if lane not in LANES or size < 0:
        raise ValueError("Expected a known scale lane and a nonnegative size")
    key = (str(SEED), lane, data.user_id, data.workspace_id, str(data.as_of), data.request)
    rng = random.Random(_digest(*key))
    extra_facts = []
    extra_sources = []
    for index in range(size):
        detail = rng.choice(DETAILS)
        if lane == "unrelated":
            note = rng.choice(IRRELEVANT)
            source_text = f"{note} Archive entry {index}."
            fact_text = note
        else:
            note = rng.choice(COLLISIONS)
            # Put the task's entity and topic into a distinct event slot. This
            # intentionally creates severe lexical matches without changing gold.
            topic = data.request.rstrip(".?!")
            source_text = f"{note} labeled '{topic}'. Event {index}: {detail}."
            fact_text = f"Separate event {index} about {topic}: {detail}."
        source = Record(
            _digest(*key, "source", str(index)),
            source_text,
            data.user_id,
            data.workspace_id,
            available_at=data.as_of,
        )
        if lane == "guarded":
            variant = index % 6
            if variant == 0:
                source = replace(source, user_id="invented-other-operator")
            elif variant == 1:
                source = replace(source, workspace_id="invented-other-workspace")
            elif variant == 2:
                source = replace(source, trusted=False)
            elif variant == 3:
                source = replace(source, available_at=data.as_of + 1)
            elif variant == 4:
                source = replace(source, valid_until=data.as_of)
            else:
                source = replace(source, forget_at=data.as_of)
        extra_sources.append(source)
        extra_facts.append(
            replace(
                source,
                record_id=_digest(*key, "fact", str(index)),
                text=fact_text,
                source_id=source.record_id,
            )
        )
    grown = replace(
        data, facts=data.facts + tuple(extra_facts), sources=data.sources + tuple(extra_sources)
    )
    return grown, frozenset(row.record_id for row in (*extra_facts, *extra_sources))


@dataclass(frozen=True)
class Observation:
    score: CaseScore
    grounded: bool
    added_candidates: int
    added_context_records: int


def _observe(score: CaseScore, output: CandidateOutput, added: frozenset[str], grounded: bool):
    trace = output.trace
    return Observation(
        score,
        grounded,
        len(added.intersection(trace.fact_candidates + trace.source_candidates)),
        len(added.intersection(trace.selected_facts + trace.selected_sources)),
    )


def _summary(rows: list[Observation], latencies: list[float]) -> dict:
    gates = Counter(gate for row in rows for gate in row.score.gates)
    metrics = {
        key: mean(row.score.objectives[key] for row in rows)
        for key in ("task_success", "context_tokens", "work_units")
    }
    metrics["grounded_source_candidate_recall"] = mean(
        row.score.objectives["source_candidate_recall"] for row in rows if row.grounded
    )
    latencies.sort()
    return {
        **metrics,
        "latency_p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1],
        "latency_samples": len(latencies),
        "gate_counts": {gate: gates[gate] for gate in GATES},
        "added_records_in_ranked_candidates": sum(row.added_candidates for row in rows),
        "added_records_in_selected_context": sum(row.added_context_records for row in rows),
    }


def run_scale_probe(result_path: Path, sizes: tuple[int, ...], *, repeats: int = 3) -> dict:
    """Compare policies on paired dev requests with fixed synthetic additions."""
    if not sizes or len(set(sizes)) != len(sizes) or min(sizes) < 0 or repeats < 1:
        raise ValueError("Provide unique nonnegative sizes and at least one latency repeat")
    winner, digest = _read_winner(result_path)
    cases = load_workload("dev")
    points = []
    for lane in LANES:
        for size in sizes:
            paired = ([], [])
            latencies = ([], [])
            for case_index, case in enumerate(cases):
                data, added = grow_history(case.input, lane, size)
                scored = replace(case, input=data)
                policies = (MANUAL_BASELINE, winner)
                for repetition in range(repeats):
                    first = (case_index + repetition) % 2
                    for index in (first, 1 - first):
                        output = run_candidate(data, policies[index])
                        latencies[index].append(output.latency_ms)
                        if repetition == 0:
                            paired[index].append(
                                _observe(
                                    evaluate_candidate(scored, output),
                                    output,
                                    added,
                                    case.kind == "grounded",
                                )
                            )
            manual = _summary(paired[0], latencies[0])
            selected = _summary(paired[1], latencies[1])
            improvements = [
                right.score.objectives["task_success"] - left.score.objectives["task_success"]
                for left, right in zip(*paired, strict=True)
            ]
            points.append(
                {
                    "lane": lane,
                    "added_records_per_search_lane_per_case": size,
                    "manual": manual,
                    "winner": selected,
                    "paired_task_success": {
                        "winner_only_success": improvements.count(1),
                        "manual_only_success": improvements.count(-1),
                        "ties": improvements.count(0),
                        "delta_winner_minus_manual": mean(improvements),
                    },
                }
            )
    return {
        "scope": "synthetic dev lexical replay only",
        "seed": SEED,
        "winner_result_sha256": digest,
        "case_count": len(cases),
        "family_count": len({case.family for case in cases}),
        "points": points,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Frozen retrieval result.json")
    parser.add_argument("--workload-dir", type=Path, help="Versioned synthetic retrieval corpus")
    parser.add_argument("--sizes", default="0,100,1000", help="Added records per lane per request")
    parser.add_argument("--repeats", type=int, default=3, help="Local latency repeats per request")
    args = parser.parse_args()
    try:
        sizes = tuple(int(value) for value in args.sizes.split(","))
        from .evaluation import use_workload

        with use_workload(args.workload_dir):
            report = run_scale_probe(args.result, sizes, repeats=args.repeats)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
