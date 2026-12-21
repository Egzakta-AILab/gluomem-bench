"""Generate a held-out retrieval pool and replay service observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DEFAULT_MANIFEST = Path("benchmarks_data/heldout_recall_v1.json")
SELECTION_SEED = "gluomem-heldout-recall-v1"
GROUP_SIZE = 30


def read_pinned_json(path: Path, expected_sha: str):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"{path}: SHA-256 differs from the pinned input")
    return json.loads(raw)


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def contains_answer(source: str, answer: str) -> bool:
    return bool(answer) and f" {answer} " in f" {source} "


@dataclass(frozen=True)
class Candidate:
    id: str
    query: str
    wording: str
    answer: str


def longmemeval_candidates(rows: list[dict]) -> Iterator[Candidate]:
    for row in rows:
        if row["question_type"] != "single-session-user" or row["question_id"].endswith("_abs"):
            continue
        marked = [
            turn
            for session in row["haystack_sessions"]
            for turn in session
            if turn.get("has_answer")
        ]
        if len(marked) == 1 and marked[0]["role"] == "user":
            yield Candidate(
                row["question_id"], row["question"], marked[0]["content"], str(row["answer"])
            )


def locomo_candidates(rows: list[dict]) -> Iterator[Candidate]:
    for row in rows:
        turns = {
            turn["dia_id"]: turn["text"]
            for key, session in row["conversation"].items()
            if key.startswith("session_") and isinstance(session, list)
            for turn in session
        }
        for idx, qa in enumerate(row["qa"]):
            evidence = qa["evidence"]
            if qa["category"] == 4 and len(evidence) == 1 and evidence[0] in turns:
                yield Candidate(
                    f"{row['sample_id']}:qa:{idx}",
                    qa["question"],
                    turns[evidence[0]],
                    str(qa.get("answer") or ""),
                )


def select_cases(directory: Path, manifest: dict) -> list[list[str]]:
    if manifest["selection"] != SELECTION_SEED:
        raise ValueError("Unknown held-out selection version")
    inputs = {
        name: read_pinned_json(directory / name, digest)
        for name, digest in manifest["source_sha256"].items()
    }
    excluded = set(manifest["exclude"])
    used_ids: set[str] = set()
    used_text: set[str] = set()
    output = []
    selected: list[tuple[str, str]] = []
    groups = (
        ("preference", longmemeval_candidates(inputs["longmemeval_oracle.json"])),
        ("dialog", locomo_candidates(inputs["locomo10.json"])),
    )
    for group, candidates in groups:
        count = 0
        for case in sorted(
            candidates,
            key=lambda row: hashlib.sha256(f"{SELECTION_SEED}:{row.id}".encode()).digest(),
        ):
            query, wording, answer = map(normalize, (case.query, case.wording, case.answer))
            if case.id in used_ids or not query or query == wording or used_text & {query, wording}:
                continue
            hashes = {
                hashlib.sha256(f"{kind}:{value}".encode()).hexdigest()
                for kind, value in (("id", case.id), ("text", query), ("text", wording))
            }
            if hashes & excluded or not contains_answer(wording, answer):
                continue
            if any(
                contains_answer(source, answer) or contains_answer(wording, gold)
                for source, gold in selected
            ):
                continue
            output.append([group, case.id, case.query, case.wording])
            used_ids.add(case.id)
            used_text.update((query, wording))
            selected.append((wording, answer))
            count += 1
            if count == GROUP_SIZE:
                break
        if count != GROUP_SIZE:
            raise ValueError(f"{group}: only {count} eligible rows, expected {GROUP_SIZE}")
    return output


def encode_cases(rows: list[list[str]]) -> bytes:
    return (json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@dataclass(frozen=True)
class RecallCase:
    group: str
    id: str
    expected: tuple[str, ...]
    allowed: frozenset[str]
    forbidden: frozenset[str] = frozenset()


def record_observation(
    group: str,
    case_id: str,
    elapsed_ms: float,
    response: Mapping,
    *,
    source_ids: Mapping[str, str],
    source_field: Literal["sources", "provenance"] = "sources",
) -> dict:
    """Record the scored fields from a successful /v1/memories:recall response."""
    hits, abstained = response.get("hits"), response.get("abstained")
    if not isinstance(hits, list) or type(abstained) is not bool:
        raise ValueError("Recall response requires a hits list and a boolean abstained flag")
    if source_field not in ("sources", "provenance"):
        raise ValueError("source_field must be sources or provenance")
    if any(
        source_id.startswith(("unmapped:", "untraceable:")) for source_id in source_ids.values()
    ):
        raise ValueError("The unmapped: and untraceable: prefixes are reserved for audit markers")

    ranked: dict[str, None] = {}
    unmapped: dict[str, str] = {}
    for index, hit in enumerate(hits, 1):
        if not isinstance(hit, dict):
            raise ValueError("Recall hits must be objects")
        evidence = hit if source_field == "sources" else hit.get("frame")
        sources = evidence.get(source_field) if isinstance(evidence, dict) else None
        if not isinstance(sources, list):
            raise ValueError(f"Recall hits require a {source_field} list in this capture mode")
        if not sources:
            ranked[f"untraceable:{index}"] = None
        for source in sources:
            ref = source.get("source_ref") if isinstance(source, dict) else None
            if not isinstance(ref, str) or not ref:
                raise ValueError("A recall evidence entry requires a source_ref")
            source_id = source_ids.get(ref)
            if source_id is None:
                source_id = unmapped.setdefault(ref, f"unmapped:{len(unmapped) + 1}")
            ranked[source_id] = None
    return {
        "group": group,
        "id": case_id,
        "elapsed_ms": elapsed_ms,
        "ranked_ids": list(ranked),
        "abstained": abstained,
        "hit_count": len(hits),
    }


def score(cases: list[RecallCase], observations: list[dict]) -> dict:
    """Count outcomes over all scheduled cases, including absent or failed calls."""
    indexed_cases = {(case.group, case.id): case for case in cases}
    if len(indexed_cases) != len(cases):
        raise ValueError("Duplicate case keys")
    indexed_observations = {}
    for row in observations:
        key = row["group"], row["id"]
        if key not in indexed_cases or key in indexed_observations:
            raise ValueError(f"Unknown or duplicate observation: {key}")
        elapsed, ranked = row["elapsed_ms"], row["ranked_ids"]
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"{key}: elapsed_ms must be a finite nonnegative number")
        if (
            not isinstance(ranked, list)
            or any(not isinstance(item, str) or not item for item in ranked)
            or len(ranked) != len(set(ranked))
        ):
            raise ValueError(f"{key}: ranked_ids must be a list of distinct source IDs")
        if "error" in row and (not isinstance(row["error"], str) or not row["error"] or ranked):
            raise ValueError(f"{key}: an error needs a nonempty message and an empty ranking")
        if "abstained" in row and type(row["abstained"]) is not bool:
            raise ValueError(f"{key}: abstained must be a boolean")
        if "hit_count" in row and (type(row["hit_count"]) is not int or row["hit_count"] < 0):
            raise ValueError(f"{key}: hit_count must be a nonnegative integer")
        indexed_observations[key] = row

    metrics = (
        "cases",
        "single_evidence",
        "multi_evidence",
        "no_answer",
        "corrections",
        "missing_observations",
        "errors",
        "over_175ms",
        "scope_violations",
        "empty_results",
        "expected_absent",
        "expected_incomplete",
        "first_choice",
        "first_choice_by_175ms",
        "expected_in_top3",
        "all_evidence_in_top3",
        "clean_abstentions",
        "stale_results",
        "verified_corrections",
    )
    totals = {case.group: dict.fromkeys(metrics, 0) for case in cases}
    timings: dict[str, list[float]] = {group: [] for group in totals}
    for key, case in indexed_cases.items():
        expected = set(case.expected)
        if (
            len(expected) != len(case.expected)
            or not (expected | case.forbidden) <= case.allowed
            or expected & case.forbidden
            or (case.forbidden and len(expected) != 1)
        ):
            raise ValueError(f"{key}: invalid evidence labels")
        counts = totals[case.group]
        counts["cases"] += 1
        counts["single_evidence"] += len(expected) == 1
        counts["multi_evidence"] += len(expected) > 1
        counts["no_answer"] += not expected
        counts["corrections"] += bool(case.forbidden)
        row = indexed_observations.get(key)
        if row is None:
            counts["missing_observations"] += 1
            continue
        elapsed, ranked = row["elapsed_ms"], row["ranked_ids"]
        timings[case.group].append(elapsed)
        timely = elapsed <= 175
        counts["over_175ms"] += not timely
        if "error" in row:
            counts["errors"] += 1
            continue

        retrieved = set(ranked)
        untraceable = bool(row.get("hit_count")) and not ranked
        scope_ok = retrieved <= case.allowed and not untraceable
        stale = bool(retrieved & case.forbidden)
        first = scope_ok and len(expected) == 1 and bool(ranked) and ranked[0] in expected
        complete_top3 = scope_ok and bool(expected) and expected <= set(ranked[:3])
        counts["scope_violations"] += not scope_ok
        counts["empty_results"] += not ranked
        counts["expected_absent"] += bool(expected) and not (retrieved & expected)
        counts["expected_incomplete"] += not expected <= retrieved
        counts["first_choice"] += first
        counts["first_choice_by_175ms"] += first and timely
        counts["expected_in_top3"] += len(expected) == 1 and complete_top3
        counts["all_evidence_in_top3"] += len(expected) > 1 and complete_top3
        abstained = row.get("abstained") is True and row.get("hit_count") == 0
        counts["clean_abstentions"] += not expected and not ranked and abstained
        counts["stale_results"] += stale
        counts["verified_corrections"] += bool(case.forbidden) and first and timely and not stale

    report = {}
    for group, durations in timings.items():
        durations.sort()
        p95_ms = durations[math.ceil(0.95 * len(durations)) - 1] if durations else None
        report[group] = {**totals[group], "p95_ms": p95_ms}
    return report


def primary_cases(rows: list[list[str]]) -> list[RecallCase]:
    groups: dict[str, set[str]] = {}
    for group, source_id, _, _ in rows:
        groups.setdefault(group, set()).add(source_id)
    return [
        RecallCase(group, source_id, (source_id,), frozenset(groups[group]))
        for group, source_id, _, _ in rows
    ]


def control_cases(rows: list[dict]) -> list[RecallCase]:
    return [
        RecallCase(
            row["group"],
            row["id"],
            tuple(row["expected"]),
            frozenset(row["candidates"]),
            frozenset(row.get("forbidden", [])),
        )
        for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(required=True, dest="command")
    generate_parser = subcommands.add_parser("generate")
    generate_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    generate_parser.add_argument("--dataset-dir", type=Path, required=True)
    generate_parser.add_argument("--output", type=Path, required=True)
    score_parser = subcommands.add_parser("score")
    score_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    inputs = score_parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--cases", type=Path)
    inputs.add_argument("--controls", type=Path)
    score_parser.add_argument("--observations", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "generate":
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            data = encode_cases(select_cases(args.dataset_dir, manifest))
            if hashlib.sha256(data).hexdigest() != manifest["output_sha256"]:
                raise ValueError("Generated output differs from the pinned selection")
            args.output.write_bytes(data)
        else:
            if args.cases:
                manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
                cases = primary_cases(read_pinned_json(args.cases, manifest["output_sha256"]))
            else:
                cases = control_cases(json.loads(args.controls.read_text(encoding="utf-8")))
            with args.observations.open(encoding="utf-8") as stream:
                observations = [json.loads(line) for line in stream if line.strip()]
            print(json.dumps(score(cases, observations), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
