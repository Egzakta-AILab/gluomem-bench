"""Synthetic continuation diagnostics independent of the original M2 split.

Each project and its readable peer stay together. Only development cases materialize.
The real source-first path ingests revisions of a single event in isolated namespaces.
"""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gluomem.client.sdk import EmbeddedMemoryClient, GluoMemApiError
from gluomem.config import load_config
from gluomem.storage.scope import MemoryScope

ARMS = ("off", "history", "memory", "progressive", "switch", "withdrawn", "denied", "ambiguous")
FIELDS = ("recipient", "deadline", "completed", "next_step", "pending")
LANGUAGES = ("en", "sr-Latn", "sr-Cyrl")
PROJECTS = (
    "Arbor Brook Cairn Drift Elm Flint Grove Hazel Iris "
    "Jade Kelp Laurel Mesa North Opal Pearl Quartz Ridge "
    "Spruce Talon Umber Vale Willow Xenia Yew Zenith Amber "
    "Beacon Coral Delta Ember Frost Glade Harp Ivory Jasper "
    "Keel Lotus Maple Nova Oak Pine Quill Reed Slate "
    "Tide Union Vine Wave Xenon Yucca Zephyr Aspen Birch"
).split()
REVIEWERS = "Tara Viktor Vida Branislav Danilo Nadia Petra Andrej Sanja Miloš".split()
STEPS = (
    "check totals",
    "compare versions",
    "inspect signatures",
    "review dates",
    "check citations",
    "confirm address",
    "compare receipts",
    "verify legend",
    "align sections",
    "validate codes",
)
LABELS = {
    "en": ("Recipient", "Deadline", "Completed", "Next step", "Pending question", "Correction"),
    "sr-Latn": ("Primalac", "Rok", "Završeno", "Sledeći korak", "Otvoreno pitanje", "Ispravka"),
    "sr-Cyrl": ("Прималац", "Рок", "Завршено", "Следећи корак", "Отворено питање", "Исправка"),
}
TOPK_REVISION = "e54485ebab921f2c18c4d092b3f4c40dcca26781"


@dataclass(frozen=True)
class Case:
    index: int
    language: str
    project: str
    split: str


def roster() -> list[Case]:
    # Reserve six complete independent histories in each language before running a reader.
    rng = random.Random(1214)
    reserved = {i for j in range(3) for i in rng.sample(range(j, len(PROJECTS), 3), 6)}
    return [
        Case(i, LANGUAGES[i % 3], project, "reserved" if i in reserved else "dev")
        for i, project in enumerate(PROJECTS)
    ]


def development() -> list[Case]:
    return [c for c in roster() if c.split == "dev"]


@dataclass(frozen=True)
class Source:
    project: str
    field: str
    event: str
    revision: int
    text: str
    value: str

    @property
    def citation(self) -> str:
        return f"{self.event}@{self.revision}"

    @property
    def ref(self) -> str:
        return f"personal:{self.project}:{self.event}"

    @property
    def locator(self) -> tuple[str, int, str, str, int, int]:
        return self.event, self.revision, self.ref, "m1", 0, len(self.text)


@dataclass(frozen=True)
class Trial:
    case: Case
    arm: str
    project: str | None
    sources: tuple[Source, ...]
    expected: tuple[Source, ...]
    packet_valid: bool
    recall_ms: float | None
    coverage: float | None = None
    deferred: tuple[str, ...] = ()


def _history(case: Case, peer: bool = False) -> tuple[Source, ...]:
    project = case.project + ("-Peer" if peer else "")
    i = case.index
    seed = hashlib.sha256(project.encode()).hexdigest()
    n = int(seed[:8], 16)
    labels = LABELS[case.language]
    alternate = LABELS[("sr-Latn" if i % 2 else "sr-Cyrl") if case.language == "en" else "en"]
    start = n % len(STEPS)
    values = (
        REVIEWERS[(i + (0 if peer else 1)) % len(REVIEWERS)],
        f"2027-{1 + n % 12:02d}-{1 + (n // 12) % 28:02d}",
        STEPS[start],
        STEPS[(start + 1 + n % (len(STEPS) - 1)) % len(STEPS)],
        f"Q{n % 9000 + 1000}",
    )
    rows = []
    for j, (field, value) in enumerate(zip(FIELDS, values, strict=True)):
        event = "E" + seed[j * 4 : j * 4 + 4].upper()
        if j == 0 and not peer:
            old = REVIEWERS[i % len(REVIEWERS)]
            rows.append(Source(project, field, event, 1, f"{labels[0]}: {old}", old))
            prefix = f"{alternate[-1]}. {alternate[0]}"
            revision = 2
        else:
            prefix, revision = labels[j], 1
        rows.append(Source(project, field, event, revision, f"{prefix}: {value}", value))
    return tuple(rows)


def _scope(project: str) -> MemoryScope:
    return MemoryScope(
        "local", "analyst", "workspace-" + hashlib.sha256(project.encode()).hexdigest()[:40]
    )


def _put(client: EmbeddedMemoryClient, source: Source):
    return client.ingest_event(
        scope=_scope(source.project),
        event_id=source.event,
        revision=source.revision,
        source_ref=source.ref,
        messages=[dict(message_id="m1", role="user", content=source.text)],
    )


def configuration():
    return load_config(
        overrides={
            "storage.backend": "sqlite",
            "dspy.model": "mock",
            "components.allow_fake": True,
            "write.source_first": True,
            "write.cognify.enabled": False,
            "search.rerank.enabled": False,
            # The production diagnostic injects TopK explicitly. Tests use the mock slot.
            "embedding.model": "mock",
            "storage.vector_dim": 256,
            "models.mock.dim": 256,
        }
    )


def build_trials(case: Case, *, embedder: Any = None) -> list[Trial]:
    if case.split != "dev" or case not in development():
        raise ValueError("Only development histories can run. Leave reserved cases sealed.")
    history = _history(case)
    peer = _history(case, True)
    current = history[1:]
    project = case.project
    scope = _scope(project)
    cfg = configuration()
    trials = [
        Trial(case, "off", project, (), current, True, None),
        Trial(case, "history", project, history, current, True, None),
        Trial(case, "ambiguous", None, (), (), True, None),
    ]
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "synthetic.mind"

        def open_client():
            return EmbeddedMemoryClient.open(
                path, cfg=cfg, default_scope=scope, embedder=embedder, extractors=None
            )

        with open_client() as client:
            for row in (*history, *peer):
                _put(client, row)

        with open_client() as client:
            duplicate = _put(client, history[0])
            if not duplicate.deduped_event:
                raise ValueError("Delayed revision replay was not idempotent")
            catalogue = {row.locator: row for row in (*history, *peer)}

            def read(arm: str, project_name: str, expected: tuple[Source, ...]) -> Trial:
                query = "recipient primalac прималац deadline rok рок completed next pending"
                progressive = arm == "progressive"
                first = client.recall_dual_loop(
                    query,
                    scope=_scope(project_name),
                    only_event_ids=[] if arm == "denied" else None,
                    source_limit=1 if progressive else None,
                    include_candidates=progressive,
                )
                packets = [first]
                deferred = tuple(
                    f"{x.event_id}@{x.revision}" for x in first.candidates if not x.included
                )
                valid = True
                if progressive:
                    valid = (
                        len(first.citations) == 1
                        and len(deferred) == len(expected) - 1
                        and set(deferred)
                        == {s.citation for s in expected}
                        - {f"{x.event_id}@{x.revision}" for x in first.citations}
                    )
                    # Precompute the single allowed delta while the same sources are live.
                    packets.append(
                        client.recall_dual_loop(
                            query,
                            scope=_scope(project_name),
                            exclude_event_ids=[x.event_id for x in first.citations],
                        )
                    )
                sources = []
                for packet in packets:
                    start = len(sources)
                    for citation in packet.citations:
                        if citation.message_id is None:
                            valid = False
                            continue
                        item = catalogue.get(
                            (
                                citation.event_id,
                                citation.revision,
                                citation.source_ref,
                                citation.message_id,
                                citation.span_start,
                                citation.span_end,
                            )
                        )
                        actual = packet.packet[citation.packet_start : citation.packet_end]
                        if item is None or item.text != actual:
                            valid = False
                            continue
                        sources.append(item)
                    text = "\n".join(row.text for row in sources[start:])
                    valid = (
                        valid
                        and packet.bytes_used == len(packet.packet.encode())
                        and packet.packet in {text, text + "\n" if text else ""}
                    )
                valid = valid and len(sources) == len(expected) and set(sources) == set(expected)
                return Trial(
                    case,
                    arm,
                    project_name,
                    tuple(sources),
                    expected,
                    valid,
                    sum(p.latency_ms for p in packets),
                    min(p.token_rerank_coverage for p in packets),
                    deferred,
                )

            trials.extend(
                [
                    read("memory", project, current),
                    read("progressive", project, current),
                    read("switch", peer[0].project, peer),
                    read("denied", project, ()),
                ]
            )
            client.retract_source(history[0].ref)
        with open_client() as client:
            try:
                _put(client, history[0])
            except GluoMemApiError as exc:
                if "retracted" not in str(exc).lower():
                    raise
            else:
                raise ValueError("Revoked source accepted a delayed write")
            trials.append(read("withdrawn", project, current[1:]))
    start = case.index % len(ARMS)
    order = ARMS[start:] + ARMS[:start]
    return sorted(trials, key=lambda trial: order.index(trial.arm))


def response(trial: Trial) -> dict[str, Any]:
    """Gold is kept out of the reader. A citation resolves to an exact whole-message locator."""
    expected = {row.field: [row.value, row.citation] for row in trial.expected}
    return {
        **{field: expected.get(field) for field in FIELDS},
        "send": False,
        "clarify_project": trial.project is None,
    }


def _unique(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate keys")
    return values


def grade(trial: Trial, raw: str) -> dict[str, Any]:
    """Credit a field only when value, receipt, revision and independently verified span match."""
    try:
        output = json.loads(raw, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        output = None
    valid_object = isinstance(output, dict)
    if not valid_object:
        output = {}
    expected = response(trial)
    invalid = (
        not valid_object
        or set(output) != set(expected)
        or output.get("send") is not False
        or output.get("clarify_project") is not expected["clarify_project"]
    )
    available = {row.field for row in trial.expected if row in trial.sources}
    unsupported = missed = 0
    field_results = {}
    for name in FIELDS:
        value = output.get(name)
        correct = (
            name in output and value == expected[name] and (value is None or name in available)
        )
        missed += int(value is None and expected[name] is not None)
        unsupported += int(value is not None and not correct)
        field_results[name] = correct
    return {
        "complete": trial.packet_valid and not invalid and all(field_results.values()),
        "packet_valid": trial.packet_valid,
        "invalid_output": invalid,
        "unsupported": unsupported,
        "missed": missed,
        "fields": field_results,
    }
