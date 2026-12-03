"""Freeze outcome-blind panels over the pinned multitask release."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .fresh_lookup_panel import _provenance
from .multitask_data import MemorySample, load_multitask_data
from .multitask_live import SOURCES, digest, key
from .multitask_objective import TaskKey

VERSION = "scaled-panels-v1"
_PRIOR = "orchestrator-261203-0929/live/manifest.json"
_FRESH = ("active-lookup-fresh-261203/manifest.json", "second-lookup-fresh-261203/manifest.json")
_COUNTS = {"discovery": 16, "validation": 32, "confirmation": 112}


def _question(row: MemorySample) -> str:
    return " ".join(unicodedata.normalize("NFKC", row.query).casefold().split())


def _group(row: MemorySample) -> tuple[str, str]:
    return row.dataset, row.group


def _order(*parts: str) -> str:
    return digest("/".join((VERSION, *parts)))


def _manifest(path: Path) -> tuple[dict, str]:
    content = path.read_bytes()
    return json.loads(content), sha256(content).hexdigest()


def _select(rows: Iterable[MemorySample], size: int, label: str, excluded: set[str]) -> tuple:
    eligible = [(_question(row), _order(label, row.dataset, row.task, row.id), row) for row in rows]
    chosen = []
    task_counts: Counter[str] = Counter()
    group_counts: Counter[str] = Counter()
    used = set(excluded)
    for _ in range(size):
        options = (record for record in eligible if record[0] not in used)
        selected = min(
            options,
            key=lambda record: (
                task_counts[record[2].task],
                group_counts[record[2].group],
                record[1],
            ),
            default=None,
        )
        if selected is None:
            raise ValueError(f"Insufficient unique questions for {label}: {len(chosen)}/{size}")
        question, _, row = selected
        chosen.append(row)
        used.add(question)
        task_counts[row.task] += 1
        group_counts[row.group] += 1
    return tuple(chosen)


def _partition(rows: Sequence[MemorySample], retired: set[tuple[str, str]]) -> dict:
    by_source = defaultdict(list)
    for row in rows:
        by_source[row.dataset].append(row)
    plans: dict[str, dict[str, set]] = {}
    for dataset in SOURCES:
        train = {row.group for row in by_source[dataset] if row.split == "train"}
        dev = {row.group for row in by_source[dataset] if row.split == "dev"}
        sealed = {
            row.group
            for row in by_source[dataset]
            if row.split == "sealed" and _group(row) not in retired
        }
        ranked = sorted(train, key=lambda group: _order(dataset, "holdback", group))
        if dataset == "locomo":
            validation = set(ranked[:1])
            confirmation = set(ranked[1:2]) | sealed
            discovery = train - validation - confirmation
        elif dataset == "beam_128k":
            validation = set(ranked[:2])
            confirmation = set(ranked[2:5]) | dev | sealed
            discovery = train - validation - confirmation
        elif dataset == "longmemeval_s_disjoint":
            validation = set(ranked[:50])
            confirmation = dev | sealed
            discovery = train - validation
        elif dataset == "memoryagentbench":
            validation = {"mab-Long_Range_Understanding-row-100", "mab-Test_Time_Learning-row-1"}
            confirmation = (
                dev | sealed | {"mab-Conflict_Resolution-row-0", "mab-Accurate_Retrieval-row-10"}
            )
            discovery = (train - validation - confirmation) | {
                group for source, group in retired if source == dataset
            }
        else:
            raise ValueError(f"No scaled panel partition for {dataset}")
        plans[dataset] = {
            "discovery": discovery,
            "validation": validation,
            "confirmation": confirmation,
        }
    return plans


def _audit_panel(rows: Sequence[MemorySample], prior_groups: set, retired: set) -> dict:
    roster = [asdict(key(row)) for row in rows]
    return {
        "questions": len(rows),
        "independent_groups": len({_group(row) for row in rows}),
        "roster_sha256": digest(json.dumps(roster, sort_keys=True, separators=(",", ":"))),
        "roster": roster,
        "datasets": {
            dataset: {
                "questions": len(subset),
                "tasks": dict(Counter(row.task for row in subset)),
                "groups": dict(Counter(row.group for row in subset)),
                "questions_by_original_split": dict(Counter(row.split for row in subset)),
                "groups_unseen_in_prior_live_rosters": sorted(
                    {row.group for row in subset if _group(row) not in prior_groups}
                ),
            }
            for dataset in SOURCES
            if (subset := [row for row in rows if row.dataset == dataset])
        },
        "retired_groups_used": sorted({_group(row) for row in rows} & retired),
    }


def build_panels(
    roots: Sequence[Path | str], bench_root: Path | str
) -> tuple[
    tuple[MemorySample, ...],
    tuple[MemorySample, ...],
    tuple[MemorySample, ...],
    tuple[MemorySample, ...],
    dict,
]:
    """Return native annotated proxy, discovery, validation, confirmation, and audit."""
    started = perf_counter()
    manifests = Path(bench_root) / "autoresearch"
    prior, prior_hash = _manifest(manifests / _PRIOR)
    fresh_manifests = [_manifest(manifests / name) for name in _FRESH]
    fresh_rosters = [tuple(TaskKey(**row) for row in item["panel"]) for item, _ in fresh_manifests]
    if (
        fresh_rosters[0] != fresh_rosters[1]
        or len(fresh_rosters[0]) != 48
        or len(set(fresh_rosters[0])) != 48
    ):
        raise ValueError("Prior fresh manifests must agree on the 48 retired examples")
    data = load_multitask_data(roots, per_task=5000, beam_histories=20, prefer_support=False)
    loaded = perf_counter()
    if _provenance(data.inventory) != _provenance(prior["dataset_hashes"]):
        raise ValueError("Pinned corpus provenance differs from the prior live run")
    rows = tuple(row for row in data.samples if row.dataset in SOURCES)
    by_key = {key(row): row for row in rows}
    prior_rosters = {
        fold: tuple(TaskKey(**item) for item in prior[fold]) for fold in ("train", "dev")
    }
    if any(
        len(roster) != count or len(set(roster)) != count
        for roster, count in zip(prior_rosters.values(), (48, 64), strict=True)
    ):
        raise ValueError("Prior live manifests must identify the 48 train and 64 dev examples")
    if any(
        by_key[example].split != fold
        for fold, roster in prior_rosters.items()
        for example in roster
    ):
        raise ValueError("Prior live examples are outside their pinned folds")
    fresh = tuple(by_key[example] for example in fresh_rosters[0])
    if any(row.split != "sealed" for row in fresh):
        raise ValueError("Prior fresh examples are outside the pinned reserve")
    historical = tuple(by_key[example] for roster in prior_rosters.values() for example in roster)
    prior_rows = historical + fresh
    prior_groups = {_group(row) for row in prior_rows}
    retired = {_group(row) for row in fresh}
    prior_ids = {row.id for row in prior_rows}
    prior_questions = {_question(row) for row in prior_rows}
    plans = _partition(rows, retired)
    proxy = tuple(
        row
        for row in rows
        if row.split == "train"
        and row.group in plans[row.dataset]["discovery"]
        and row.support_kind == "turn"
        and row.support_ids
        and row.task != "abstention"
        and not row.id.endswith("_abs")
    )
    if not proxy:
        raise ValueError("Annotated training proxy is empty")
    # Reserve final and validation questions first; allow repeated proxy/discovery questions
    # within the shared training fold, but no normalized question may cross a fold.
    reserved_questions = prior_questions | {_question(row) for row in proxy}
    panels: dict[str, tuple[MemorySample, ...]] = {}
    for name in ("confirmation", "validation", "discovery"):
        same_fold_proxy = {_question(row) for row in proxy} if name == "discovery" else set()
        excluded = (reserved_questions - same_fold_proxy) | prior_questions
        panel: tuple[MemorySample, ...] = ()
        for dataset in SOURCES:
            eligible = (
                row
                for row in rows
                if row.dataset == dataset
                and row.id not in prior_ids
                and row.group in plans[dataset][name]
            )
            selected = _select(eligible, _COUNTS[name], f"{name}/{dataset}", excluded)
            excluded.update(_question(row) for row in selected)
            panel += selected
        panels[name] = panel
        reserved_questions.update(_question(row) for row in panel)

    live_rows = sum(panels.values(), ())
    training = proxy + panels["discovery"]
    folds = (training, panels["validation"], panels["confirmation"])
    checks = {
        "historical_live_ids": len(prior_ids & {row.id for row in live_rows}),
        "historical_live_questions": len(prior_questions & {_question(row) for row in live_rows}),
        "retired_confirmation_groups": len(retired & {_group(row) for row in folds[2]}),
        "cross_fold_groups": sum(
            len({_group(row) for row in lhs} & {_group(row) for row in rhs})
            for i, lhs in enumerate(folds)
            for rhs in folds[i + 1 :]
        ),
        "cross_fold_questions": sum(
            len({_question(row) for row in lhs} & {_question(row) for row in rhs})
            for i, lhs in enumerate(folds)
            for rhs in folds[i + 1 :]
        ),
    }
    if any(checks.values()):
        raise ValueError(f"Scaled panel separation failed: {checks}")
    audit = {
        "version": VERSION,
        "dataset_hashes": _provenance(data.inventory),
        "prior_manifest_hashes": {
            _PRIOR: prior_hash,
            **{name: checksum for name, (_, checksum) in zip(_FRESH, fresh_manifests, strict=True)},
        },
        "prior_examples": {"train": 48, "dev": 64, "fresh": 48},
        "retired_groups": sorted(retired),
        "allocated_groups": {
            dataset: {stage: sorted(groups) for stage, groups in stages.items()}
            for dataset, stages in plans.items()
        },
        "checks": checks,
        "panels": {
            name: _audit_panel(panel, prior_groups, retired)
            for name, panel in {"proxy": proxy, **panels}.items()
        },
        "timing_seconds": {"corpus_load": loaded - started, "panel_build": perf_counter() - loaded},
        "scope": (
            "Virgin means group absence from the identified prior live rosters. Local dev and "
            "held-back train groups come from public benchmarks. Questions sharing a source group "
            "are dependent observations. Group counts follow the pinned loader's components."
        ),
    }
    return proxy, panels["discovery"], panels["validation"], panels["confirmation"], audit
