"""Read pinned public benchmark inputs for the local joint memory experiment.

The returned samples keep benchmark references separate from context units.
Only counts, source hashes, and public identifiers belong in result receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from gluomem_bench.bench.adapters.locomo import LoCoMoAdapter
from gluomem_bench.bench.adapters.longmemeval import LongMemEvalAdapter, _parse_session_date
from gluomem_bench.bench.adapters.memoryagentbench import (
    CONFLICT_INSTRUCTIONS,
    MemoryAgentBenchConflictAdapter,
)
from gluomem_bench.bench.beam_suite import dataset_spec, iter_parquet_adapters
from gluomem_bench.bench.mab_suite import DATA_REVISION, PINNED_FILES, MABSuite
from gluomem_bench.config import AppConfig, BenchmarkConfig, BenchmarkDatasetEntry

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from datetime import datetime

    from gluomem_bench.ingest import Conversation

Split = Literal["train", "dev", "sealed", "diagnostic"]
BEAM_FILE = "100K-00000-of-00001.parquet"
MAB_FILE = "Conflict_Resolution-00000-of-00001.parquet"


@dataclass(frozen=True, slots=True)
class ContextUnit:
    id: str
    text: str = field(repr=False)
    timestamp: datetime | None = None
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class MemorySample:
    dataset: str
    task: str
    id: str
    group: str
    split: Split
    query: str = field(repr=False)
    units: tuple[ContextUnit, ...] = field(repr=False)
    support_ids: tuple[str, ...] = ()
    gold: str = field(default="", repr=False)
    instructions: str = field(default="", repr=False)
    support_kind: str | None = None
    support_session_ids: tuple[str, ...] = ()
    question_date: str | None = None
    reader_query: str | None = field(default=None, repr=False)
    native_task: str | None = None


@dataclass(frozen=True, slots=True)
class MultiTaskData:
    samples: tuple[MemorySample, ...]
    inventory: dict[str, dict]


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _find(roots: Sequence[Path], *names: str) -> Path | None:
    return next((root / name for root in roots for name in names if (root / name).is_file()), None)


def _turn_units(history: Conversation) -> tuple[ContextUnit, ...]:
    return tuple(
        ContextUnit(
            str(turn.dia_id),
            f"{turn.speaker}: {turn.text}",
            session.date_time,
            f"{history.conv_id}:{session.index}",
        )
        for session in history.sessions
        for turn in session.turns
        if turn.dia_id is not None
    )


def _locomo(adapter: LoCoMoAdapter, seed: str) -> list[MemorySample]:
    histories = {c.conv_id: _turn_units(c) for c in adapter.conversations()}
    holdout = sorted(set(histories) - {"conv-47"}, key=lambda cid: _digest(f"{seed}:locomo:{cid}"))
    partitions: dict[str, Split] = {"conv-47": "dev"}
    for index, cid in enumerate(holdout):
        partitions[cid] = "sealed" if index < 3 else "train"
    # Dn:n is only unique inside a conversation.
    ids = {cid: Counter(u.id for u in units) for cid, units in histories.items()}
    out = []
    for sample in adapter.load():
        units = histories[sample.conv_id]
        references = tuple(dict.fromkeys(sample.evidence))
        support = references if all(ids[sample.conv_id][ref] == 1 for ref in references) else ()
        out.append(
            MemorySample(
                "locomo",
                sample.category_name,
                sample.id,
                sample.conv_id,
                partitions[sample.conv_id],
                sample.question,
                units,
                support,
                sample.gold,
                support_kind="turn" if support else None,
            )
        )
    return out


def _components(memberships: dict[str, set[str]]) -> dict[str, str]:
    """Connect by transitive overlap. Canonical component IDs are order independent."""
    parents = {member: member for member in memberships}
    owners: dict[str, str] = {}

    def root(member: str) -> str:
        while parents[member] != member:
            parents[member] = parents[parents[member]]
            member = parents[member]
        return member

    for member, keys in memberships.items():
        for key in keys:
            left, right = root(member), root(owners.setdefault(key, member))
            parents[max(left, right)] = min(left, right)

    return {member: root(member) for member in memberships}


def _question_key(question: str) -> str:
    return "question:" + _digest(" ".join(question.lower().split()))


def _lme(
    adapters: dict[str, LongMemEvalAdapter], seed: str, *, controlled: bool = False
) -> list[MemorySample]:
    memberships: dict[str, set[str]] = defaultdict(set)

    out = []
    targets: dict[str, set[str]] = defaultdict(set)
    session_keys = {}
    for dataset, adapter in adapters.items():
        for row in adapter._raw_questions():
            qid = row["question_id"]
            group_keys = memberships[qid]
            qkey = _question_key(row["question"])
            group_keys.add(qkey)
            targets[qid].update((qkey, "alias:" + qid.removesuffix("_abs")))
            # A question's abstention variant belongs beside its answerable alias.
            group_keys.add("alias:" + qid.removesuffix("_abs"))
            units, support = [], []
            sessions = row["haystack_session_ids"]
            for index, (sid, date, turns) in enumerate(
                zip(sessions, row["haystack_dates"], row["haystack_sessions"], strict=True)
            ):
                # Same source ID, or same ordered conversation under a different ID.
                # Session dates and has_answer flags are question-specific.
                content = json.dumps([(t["role"], t["content"]) for t in turns], ensure_ascii=False)
                keys = ("sid:" + sid, "chat:" + _digest(content))
                group_keys.update(keys)
                if sid in row["answer_session_ids"] or any(
                    t.get("has_answer") is True for t in turns
                ):
                    targets[qid].update(keys)
                timestamp = _parse_session_date(date, where=qid)
                # Native names include answer_* and would reveal the evidence.
                occurrence = f"session-{index + 1}"
                session_keys[dataset, qid, occurrence] = keys
                for ti, turn in enumerate(turns):
                    text = turn["content"].strip()
                    if not text:
                        continue
                    unit_id = f"{occurrence}:{ti}"
                    units.append(
                        ContextUnit(unit_id, f"{turn['role']}: {text}", timestamp, occurrence)
                    )
                    if turn.get("has_answer") is True:
                        support.append(unit_id)
            support_sessions = tuple(
                f"session-{index + 1}"
                for index, sid in enumerate(sessions)
                if sid in row["answer_session_ids"]
            )
            out.append(
                MemorySample(
                    dataset,
                    "abstention" if qid.endswith("_abs") else row["question_type"],
                    qid,
                    qid,
                    "diagnostic",
                    row["question"],
                    tuple(units),
                    tuple(support),
                    str(row["answer"]),
                    support_kind="turn" if support else None,
                    support_session_ids=support_sessions,
                    question_date=row.get("question_date"),
                    native_task=row["question_type"],
                )
            )
        # The exhaustive join needs hashes and true evidence flags, not adapter-owned raw bytes.
        adapter._raw = None
    source_groups = _components(memberships)
    originals = [replace(row, group=source_groups[row.group]) for row in out]
    if not controlled:
        return originals

    groups = _components(targets)
    s_rows = [row for row in out if row.dataset == "longmemeval_s"]
    splits = _allocate({groups[row.id] for row in s_rows}, f"{seed}:longmemeval-controlled")
    if not splits:
        return originals
    # Drop sessions with any source ID or exact-content alias seen across folds.
    # Target sessions link by both keys and remain intact unless also used as
    # distractors across folds, in which case preserve them on their target fold.
    uses = defaultdict(set)
    owners = defaultdict(set)
    for row in s_rows:
        split = splits[groups[row.id]]
        labelled_sessions = set(row.support_session_ids)
        labelled_sessions.update(u.session_id for u in row.units if u.id in row.support_ids)
        for session_id in {unit.session_id for unit in row.units}:
            for key in session_keys[row.dataset, row.id, session_id]:
                uses[key].add(split)
                if session_id in labelled_sessions:
                    owners[key].add(split)
    for row in s_rows:
        group = groups[row.id]
        split = splits[group]
        allowed = {
            session_id
            for session_id in {unit.session_id for unit in row.units}
            if all(
                len(uses[key]) == 1 or owners[key] == {split}
                for key in session_keys[row.dataset, row.id, session_id]
            )
        }
        if not set(row.support_session_ids) <= allowed:
            raise ValueError("controlled LongMemEval partition would remove annotated support")
        units = tuple(unit for unit in row.units if unit.session_id in allowed)
        if not units:
            continue
        if not set(row.support_ids) <= {unit.id for unit in units}:
            raise ValueError("controlled LongMemEval partition would remove annotated turns")
        originals.append(
            replace(
                row,
                dataset="longmemeval_s_disjoint",
                group=group,
                split=split,
                units=units,
            )
        )
    return originals


def _allocate(groups: set[str], seed: str) -> dict[str, Split]:
    if len(groups) < 3:
        return {}
    ranked = sorted(groups, key=lambda group: _digest(f"{seed}:{group}"))
    boundary = max(1, len(ranked) // 5)
    return {
        group: ("sealed" if index < boundary else "dev" if index < 2 * boundary else "train")
        for index, group in enumerate(ranked)
    }


def _beam_refs(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for child in value.values():
            yield from _beam_refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from _beam_refs(child)
    elif isinstance(value, (str, int)):
        yield str(value)


def _beam(path: Path, limit: int, seed: str) -> list[MemorySample]:
    rows = []
    memberships = {}
    for index, adapter in enumerate(
        iter_parquet_adapters("100K", path.parent, require_timestamps=False)
    ):
        if index >= limit:
            continue
        (history,) = adapter.conversations()
        units = _turn_units(history)
        # Substantial exact repeated messages or exact probes link histories.
        keys = {"message:" + _digest(" ".join(u.text.split())) for u in units if len(u.text) >= 120}
        memberships[history.conv_id] = keys
        refs = defaultdict(list)
        for unit_id, source_id in adapter.chat_message_ids().items():
            refs[str(source_id)].append(unit_id)
        by_index = {qi: q for _, qi, _, q in adapter._probes()}
        for qi, sample in enumerate(adapter.load()):
            probe = by_index[qi]
            keys.add(_question_key(sample.question))
            references = tuple(dict.fromkeys(_beam_refs(probe.get("source_chat_ids"))))
            support = (
                tuple(refs[ref][0] for ref in references)
                if all(len(refs[ref]) == 1 for ref in references)
                else ()
            )
            if sample.category_name == "abstention" or sample.metadata.get("reference_anomaly"):
                support = ()
            rows.append(
                MemorySample(
                    "beam_128k",
                    sample.category_name,
                    sample.id,
                    history.conv_id,
                    "diagnostic",
                    sample.question,
                    units,
                    support,
                    json.dumps(probe["rubric"]),
                    support_kind="turn" if support else None,
                )
            )
    groups = _components(memberships)
    # History 1 was the original comparison; keep its component in development.
    historical_group = groups.get("beam-100K-1")
    partitions = _allocate(set(groups.values()) - {historical_group}, f"{seed}:beam")
    if partitions:
        partitions[historical_group] = "dev"
    return [
        replace(row, group=groups[row.group], split=partitions.get(groups[row.group], "diagnostic"))
        for row in rows
    ]


def _document_units(text: str, history_id: str, max_bytes: int = 768) -> tuple[ContextUnit, ...]:
    """Split a passage losslessly into context-budget-sized source units."""
    if max_bytes < 4:
        raise ValueError("document byte cap must fit a UTF-8 codepoint")
    units = []
    encoded = text.encode("utf-8")
    offset = 0
    while offset < len(encoded):
        bounded = encoded[offset : offset + max_bytes].decode("utf-8", errors="ignore")
        if offset + max_bytes < len(encoded):
            boundary = max(bounded.rfind(mark) for mark in (" ", "\n", "\t"))
            if boundary >= len(bounded) // 2:
                bounded = bounded[: boundary + 1]
        units.append(ContextUnit(f"{history_id}:chunk:{len(units)}", bounded, None, history_id))
        offset += len(bounded.encode("utf-8"))
    return tuple(units)


def _mab(adapter: MemoryAgentBenchConflictAdapter) -> list[MemorySample]:
    histories = {
        c.conv_id: _document_units(
            "".join(t.text for session in c.sessions for t in session.turns), c.conv_id
        )
        for c in adapter.conversations()
    }
    # Keep both 6K fact pools in one group because QA can reuse underlying facts.
    return [
        MemorySample(
            "memoryagentbench",
            s.category_name,
            s.id,
            "mab-factconsolidation",
            "diagnostic",
            s.question,
            histories[s.conv_id],
            (),
            s.gold,
            s.task_instructions,
        )
        for s in adapter.load()
    ]


def _mab_full(suite: MABSuite, seed: str) -> list[MemorySample]:
    memberships = defaultdict(set)
    histories = {}
    for history in suite.histories:
        # Source variants share base passages. Also link exact or substantial
        # repeated text and questions across otherwise different source names.
        base = history.source
        if base.startswith("factconsolidation_"):
            base = "factconsolidation"
        elif base.startswith("eventqa_"):
            base = "eventqa"
        keys = memberships[history.id]
        keys.update(("source:" + base, "context:" + history.context_sha256))
        keys.update(
            "paragraph:" + _digest(" ".join(line.split()))
            for line in history.context.splitlines()
            if len(line) >= 160
        )
        histories[history.id] = _document_units(history.context, history.id)
    for case in suite.cases:
        memberships[case.sample.conv_id].update(
            (
                _question_key(case.sample.question),
                f"qa:{case.source}:{case.source_id}",
            )
        )
    groups = _components(memberships)
    # MAB contains LongMemEval directly. Keep it away from partition selection.
    lme_groups = {
        groups[history.id] for history in suite.histories if history.source == "longmemeval_s*"
    }
    splits = _allocate(set(groups.values()) - lme_groups, f"{seed}:mab")
    return [
        MemorySample(
            "memoryagentbench",
            case.source,
            case.sample.id,
            groups[case.sample.conv_id],
            splits.get(groups[case.sample.conv_id], "diagnostic"),
            case.sample.question,
            histories[case.sample.conv_id],
            (),
            case.sample.gold,
            CONFLICT_INSTRUCTIONS if case.family == "Conflict_Resolution" else "",
            reader_query=suite.reader_question(case, agent="rag"),
        )
        for case in suite.cases
    ]


def _receipt(rows: Sequence[MemorySample], **provenance: object) -> dict:
    return {
        **provenance,
        "status": "loaded",
        "questions": len(rows),
        "groups": len({row.group for row in rows}),
        "histories": len({id(row.units) for row in rows}),
        "tasks": dict(Counter(row.task for row in rows)),
        "rows_by_split": dict(Counter(row.split for row in rows)),
        "turn_labeled": sum(bool(row.support_ids) for row in rows),
        "session_labeled": sum(bool(row.support_session_ids) for row in rows),
    }


def load_multitask_data(
    data_dir: Path | str | Sequence[Path | str],
    *,
    per_task: int = 4,
    seed: str = "joint-memory-v1",
    beam_histories: int = 20,
    prefer_support: bool = True,
) -> MultiTaskData:
    """Admit verified local sources and hash-sample within dataset/split/task.

    LoCoMo conv-47 is historical development; other splits are local partitions
    of public data. LongMemEval Oracle is an evidence-only diagnostic. Aliases
    and shared sessions across the two variants share a component ID. BEAM
    uses all 20 source histories by default. A full archived MAB snapshot
    enables four families; a loose conflict shard enables the two 6K tasks.
    Set prefer_support=False for question sampling independent of annotation
    availability. No corpus, prompts, or judgments are transmitted.
    """
    if per_task < 1 or not 1 <= beam_histories <= 20:
        raise ValueError("per_task must be positive and beam_histories must be between 1 and 20")
    roots = (Path(data_dir),) if isinstance(data_dir, (Path, str)) else tuple(map(Path, data_dir))
    roots = tuple(root.expanduser() for root in roots)
    cfg = AppConfig.model_construct(benchmark=BenchmarkConfig())
    entries = cfg.benchmark.datasets
    all_rows: list[MemorySample] = []
    inventory: dict[str, dict] = {}
    lme: dict[str, LongMemEvalAdapter] = {}
    for key in ("locomo", "longmemeval_s", "longmemeval_oracle"):
        entry = entries[key]
        path = _find(roots, entry.file)
        source = {"file": entry.file, "url": entry.url, "sha256": entry.sha256}
        if path is None:
            inventory[key] = {"status": "missing", **source}
        elif key == "locomo":
            adapter = LoCoMoAdapter(cfg, path=path)
            rows = _locomo(adapter, seed)
            inventory[key] = _receipt(rows, **source, excluded=adapter.excluded_counts())
            all_rows.extend(rows)
        else:
            lme[key] = LongMemEvalAdapter(cfg, key, path=path)
    lme_rows = _lme(lme, seed, controlled=True)
    for key in lme:
        rows = [row for row in lme_rows if row.dataset == key]
        entry = entries[key]
        inventory[key] = _receipt(rows, file=entry.file, url=entry.url, sha256=entry.sha256)
    controlled_rows = [row for row in lme_rows if row.dataset == "longmemeval_s_disjoint"]
    if controlled_rows:
        inventory["longmemeval_s_disjoint"] = _receipt(
            controlled_rows,
            file=entries["longmemeval_s"].file,
            sha256=entries["longmemeval_s"].sha256,
            scope="adapted S with cross-fold distractor sessions removed",
        )
    all_rows.extend(lme_rows)

    beam = _find(roots, BEAM_FILE)
    beam_source = dataset_spec("100K")["files"][0]
    if beam is None:
        inventory["beam_128k"] = {"status": "missing", **beam_source}
    else:
        rows = _beam(beam, beam_histories, seed)
        inventory["beam_128k"] = _receipt(
            rows,
            **beam_source,
            release_histories=20,
            tier="128K",
            storage_split="100K",
        )
        all_rows.extend(rows)

    mab = _find(roots, MAB_FILE, f"data/{MAB_FILE}", "mab-conflict.parquet")
    mab_source = {
        "file": MAB_FILE,
        "url": f"https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/{DATA_REVISION}/data/{MAB_FILE}",
        "sha256": PINNED_FILES[f"data/{MAB_FILE}"],
    }
    suite_root = next((root for root in roots if (root / "data" / MAB_FILE).is_file()), None)
    if suite_root is not None:
        suite = MABSuite.from_directory(suite_root)
        rows = _mab_full(suite, seed)
        inventory["memoryagentbench"] = _receipt(
            rows,
            data_revision=DATA_REVISION,
            scope="four official families, lossless chunks up to 768 UTF-8 bytes",
            files={
                name: sha
                for name, sha in suite.receipt["files"].items()
                if name.endswith(".parquet")
            },
        )
        all_rows.extend(rows)
    elif mab is None:
        inventory["memoryagentbench"] = {"status": "missing", **mab_source}
    else:
        entries["memoryagentbench_conflict"] = BenchmarkDatasetEntry(**mab_source)
        rows = _mab(MemoryAgentBenchConflictAdapter(cfg, path=mab))
        inventory["memoryagentbench"] = _receipt(rows, **mab_source, scope="6K conflict rows")
        all_rows.extend(rows)

    # Pair the sibling variants by applying the same deterministic priority.
    buckets = defaultdict(list)
    for row in all_rows:
        buckets[(row.dataset, row.split, row.task)].append(row)
    selected = tuple(
        row
        for _, bucket in sorted(buckets.items())
        for row in sorted(
            bucket,
            key=lambda r: (
                prefer_support and not r.support_ids,
                _digest(f"{seed}:{r.task}:{r.id}"),
            ),
        )[:per_task]
    )
    for key, entry in inventory.items():
        sampled = [row for row in selected if row.dataset == key]
        entry["prefer_support"] = prefer_support
        entry["sampled"] = len(sampled)
        entry["sampled_by_split"] = dict(Counter(row.split for row in sampled))
    return MultiTaskData(selected, inventory)


def main() -> None:
    """Print a redacted inventory and sampled public row IDs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--per-task", type=int, default=4)
    parser.add_argument("--seed", default="joint-memory-v1")
    parser.add_argument("--beam-histories", type=int, default=20)
    parser.add_argument(
        "--prefer-support",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="prioritize rows with native turn labels before deterministic sampling",
    )
    args = parser.parse_args()
    data = load_multitask_data(
        args.data_dir,
        per_task=args.per_task,
        seed=args.seed,
        beam_histories=args.beam_histories,
        prefer_support=args.prefer_support,
    )
    print(
        json.dumps(
            {
                "inventory": data.inventory,
                "selection": [
                    {
                        "dataset": row.dataset,
                        "task": row.task,
                        "id": row.id,
                        "group": row.group,
                        "split": row.split,
                    }
                    for row in data.samples
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
