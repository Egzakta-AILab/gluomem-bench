"""Deterministic confirmation panel from previously reserved benchmark groups."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from functools import cache
from pathlib import Path

from .multitask_data import ContextUnit, MemorySample, load_multitask_data
from .multitask_live import SOURCES, digest, key
from .multitask_objective import TaskKey

PANEL_VERSION = "fresh-lookup-v1"
PER_DATASET = 12


def _priority(dataset: str, value: str) -> str:
    return digest(f"{PANEL_VERSION}/{dataset}/{value}")


def _round_robin(rows: Sequence[MemorySample]) -> tuple[MemorySample, ...]:
    """Balance task counts and favor groups used least across all tasks."""
    panel = []
    for dataset in SOURCES:
        remaining = [row for row in rows if row.dataset == dataset]
        if dataset in {"locomo", "beam_128k"}:
            groups = {row.group for row in remaining}
            if len(groups) < 3:
                raise ValueError(f"Insufficient independent reserve groups for {dataset}")
            admitted = set(sorted(groups, key=lambda group: _priority(dataset, group))[:2])
            remaining = [row for row in remaining if row.group in admitted]
        if len(remaining) < PER_DATASET:
            raise ValueError(f"Insufficient reserved questions for {dataset}")
        task_uses: Counter[str] = Counter()
        group_uses: Counter[str] = Counter()
        for _ in range(PER_DATASET):
            row = min(
                remaining,
                key=lambda row: (
                    task_uses[row.task],
                    group_uses[row.group],
                    _priority(dataset, row.task),
                    _priority(dataset, row.id),
                ),
            )
            panel.append(row)
            task_uses[row.task] += 1
            group_uses[row.group] += 1
            remaining.remove(row)
    return tuple(panel)


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _comparison(fresh: Sequence[MemorySample], prior: Sequence[MemorySample]) -> dict[str, int]:
    @cache
    def hashes(units: tuple[ContextUnit, ...]) -> tuple[str, frozenset[str]]:
        sessions = defaultdict(list)
        source = []
        for unit in units:
            text = _normalize(unit.text)
            source.append(text)
            if unit.session_id is not None:
                sessions[unit.session_id].append(text)
        return (
            digest("\n".join(source)),
            frozenset(digest("\n".join(session)) for session in sessions.values()),
        )

    def fingerprints(rows: Sequence[MemorySample]) -> dict[str, set]:
        # Several questions may share a large native history.
        by_identity = {id(row.units): row.units for row in rows}
        content = [hashes(units) for units in by_identity.values()]
        return {
            "example_ids": {row.id for row in rows},
            "groups": {(row.dataset, row.group) for row in rows},
            "normalized_questions": {_normalize(row.query) for row in rows},
            "ordered_histories": {history for history, _ in content},
            "ordered_sessions": set().union(*(sessions for _, sessions in content)),
        }

    left, right = fingerprints(fresh), fingerprints(prior)
    return {name: len(values & right[name]) for name, values in left.items()}


def _provenance(inventory: Mapping) -> dict:
    # Sampling counts differ because the fresh selector uses the complete inventory.
    sample_fields = {"sampled", "sampled_by_split", "prefer_support"}
    return {
        dataset: {name: value for name, value in receipt.items() if name not in sample_fields}
        for dataset, receipt in inventory.items()
    }


def fresh_panel_with_audit(
    data_dirs: Path | str | Sequence[Path | str],
    prior_manifest: Mapping | Path | str,
) -> tuple[tuple[MemorySample, ...], dict]:
    """Select 48 reserved questions and verify separation from the prior 112.

    LoCoMo and BEAM use native dialogue turns. MAB uses the losslessly chunked
    native context. LongMemEval-S uses the existing adapted split, which
    retains native annotations and removes shared distractors between folds.
    """
    if isinstance(prior_manifest, (Path, str)):
        prior_manifest = json.loads(Path(prior_manifest).read_text(encoding="utf-8"))

    data = load_multitask_data(data_dirs, per_task=2**31, prefer_support=False)
    if _provenance(data.inventory) != _provenance(prior_manifest["dataset_hashes"]):
        raise ValueError("Native corpus inventory does not match the prior manifest")
    by_key = {key(row): row for row in data.samples}
    prior = {}
    for split, count in (("train", 48), ("dev", 64)):
        roster = [TaskKey(**entry) for entry in prior_manifest[split]]
        if len(roster) != count or len(set(roster)) != count:
            raise ValueError(f"Unexpected prior {split} roster")
        prior[split] = tuple(by_key[entry] for entry in roster)
        if any(row.split != split for row in prior[split]):
            raise ValueError(f"Prior {split} rows are outside the pinned fold")

    reserved = tuple(
        row for row in data.samples if row.dataset in SOURCES and row.split == "sealed"
    )
    panel = _round_robin(reserved)
    overlap = {split: _comparison(panel, rows) for split, rows in prior.items()}
    if any(count for comparison in overlap.values() for count in comparison.values()):
        raise ValueError(f"Fresh roster overlaps prior panel: {overlap}")

    group_partition = {}
    for dataset in SOURCES:
        selected = [row for row in panel if row.dataset == dataset]
        retired = {row.group for row in selected}
        group_partition[dataset] = {
            "tasks": dict(sorted(Counter(row.task for row in selected).items())),
            "selected_per_group": dict(sorted(Counter(row.group for row in selected).items())),
            "retired_groups": sorted(retired),
            "remaining_reserved_groups": sorted(
                {row.group for row in reserved if row.dataset == dataset} - retired
            ),
        }

    return panel, {
        "version": PANEL_VERSION,
        "source_fold": "sealed",
        "examples_per_dataset": PER_DATASET,
        "roster": [asdict(key(row)) for row in panel],
        "prior_panel_sizes": {split: len(rows) for split, rows in prior.items()},
        "exact_overlap": overlap,
        "datasets": group_partition,
        "scope": {
            "longmemeval_s_disjoint": "adapted native annotated LongMemEval-S histories",
            "memoryagentbench": "both reserved Test_Time_Learning groups, exhausting the reserve",
            "content_overlap": "ordered histories and sessions, normalized case and whitespace",
            "final_test": "exclude all questions in retired groups",
        },
    }


def fresh_panel(
    data_dirs: Path | str | Sequence[Path | str],
    prior_manifest: Mapping | Path | str,
) -> tuple[MemorySample, ...]:
    """Return the fresh 48-question panel in its fixed order."""
    return fresh_panel_with_audit(data_dirs, prior_manifest)[0]


def main() -> None:
    """Print only public identifiers and overlap counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--prior-manifest", type=Path, required=True)
    args = parser.parse_args()
    _, audit = fresh_panel_with_audit(args.data_dir, args.prior_manifest)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
