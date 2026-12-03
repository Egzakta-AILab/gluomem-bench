"""Reproduce the bounded no-network embedded-memory workflow replay."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import AppConfig
from gluomem.context.working_memory import estimate_tokens
from gluomem.embedding.providers import MockEmbedder
from gluomem.storage.scope import MemoryScope

from gluomem_bench.optimization import scaled_ada, scaled_gepa
from gluomem_bench.optimization.campaign import write_json

SEED = 42
BUDGET = 12
DEPTHS = (3, 6, 10)
SPACE = {
    "depth": DEPTHS,
    "verified": ("required", "allow_frame"),
    "relevance": ("all", "partial", "strong", "exact"),
    "source_budget": (20, 40, 80, 140),
    "max_sources": (1, 2, 4),
}
BASE = {
    "depth": 10,
    "verified": "allow_frame",
    "relevance": "all",
    "source_budget": 140,
    "max_sources": 4,
}
_WORDS = re.compile(r"[^\W\d_]+")
_STOP = frozenset("a an and are as at be by for from is it of on or per the to with".split())


@dataclass(frozen=True)
class Template:
    name: str
    action: str
    primary: str
    neighbor: str
    initial: str
    revised: str
    other: str


TEMPLATES = (
    Template(
        "dispatch",
        "prepare shipment",
        "delivery route",
        "delivery label",
        "use the canal gate",
        "use the avenue gate",
        "print the orange label",
    ),
    Template(
        "onboarding",
        "draft welcome note",
        "orientation location",
        "orientation contact",
        "meet in room Elm",
        "meet in room Ash",
        "contact the floor coordinator",
    ),
    Template(
        "workshop",
        "prepare setup",
        "equipment storage",
        "equipment supplier",
        "use the lower shelf",
        "use the locked cabinet",
        "call the machine depot",
    ),
    Template(
        "events",
        "make checklist",
        "access procedure",
        "access hours",
        "obtain a guest badge",
        "collect a paper pass",
        "open after midday",
    ),
    Template(
        "expenses",
        "prepare filing",
        "refund approval",
        "refund contact",
        "ask the team lead",
        "ask the finance lead",
        "email the travel desk",
    ),
    Template(
        "care",
        "draft volunteer handover",
        "plant watering",
        "plant lighting",
        "water before breakfast",
        "water after lunch",
        "leave under indirect light",
    ),
)
TOPICS = (
    "amber studio",
    "beech annex",
    "copper shed",
    "drift office",
    "ember hall",
    "fern depot",
    "grove kiosk",
    "hazel workshop",
    "iris gallery",
    "jade center",
    "kite pavilion",
    "linden hub",
    "maple court",
    "north loft",
    "opal theater",
    "pine library",
    "quartz yard",
    "reed market",
    "sage garden",
    "tulip station",
    "umber room",
    "vale kitchen",
    "willow house",
    "yarrow lab",
)


@dataclass(frozen=True)
class Checkpoint:
    group: str
    template: str
    stage: str
    query: str
    expected: str | None
    forbidden: tuple[str, ...]
    scope: MemoryScope
    recalls: dict


def _write(client, event, text, scope, *, revision=1, day=1, role="user"):
    date = f"2025-04-{day:02d}"
    return client.ingest_event(
        event_id=event,
        source_ref=event,
        source_type="chat_turn",
        event_time=date,
        created_at=date,
        revision=revision,
        scope=scope,
        messages=[
            {
                "message_id": "statement",
                "role": role,
                "participant_id": "recorder",
                "content": text,
                "timestamp": date,
            }
        ],
    )


def _snapshot(client, group, template, stage, query, expected, forbidden, scope, day):
    recalls = {
        depth: client.recall(
            query,
            k=depth,
            scope=scope,
            include_sources=True,
            now_iso=f"2025-04-{day:02d}",
        )
        for depth in DEPTHS
    }
    for recall in recalls.values():
        text = recall.model_dump_json()
        if any(value in text for value in forbidden[:3]):
            raise AssertionError(f"Current product recall crossed scope at {group}/{stage}")
        for hit in recall.hits:
            if _scope(hit.frame) != scope.as_tuple() or hit.frame.status != "active":
                raise AssertionError(f"Ineligible product recall at {group}/{stage}")
    return Checkpoint(group, template, stage, query, expected, forbidden, scope, recalls)


def _group(client, index, template):
    topic = TOPICS[index]
    group = f"person-{index}/workspace-{index}"
    scope = MemoryScope("synthetic", f"person-{index}", f"workspace-{index}")
    other_person = MemoryScope("synthetic", "different-person", f"workspace-{index}")
    other_workspace = MemoryScope("synthetic", f"person-{index}", "different-workspace")
    other_tenant = MemoryScope("different-tenant", f"person-{index}", f"workspace-{index}")
    primary = f"{topic} {template.primary}"
    secondary = f"{topic} {template.neighbor}"
    queries = (
        f"{primary} for {template.action}",
        f"{secondary} for {template.action}",
        f"stock inventory for {topic}",
    )
    original = f"{primary.title()}: {template.initial}."
    revised = f"{primary.title()}: {template.revised}."
    related = f"{secondary.title()}: {template.other}."
    private = tuple(f"{primary.title()}: private marker {i}." for i in range(3))
    for scope_, text in zip((other_person, other_workspace, other_tenant), private, strict=True):
        _write(client, "record", text, scope_)
        probe = client.recall(primary, include_sources=True, scope=scope_)
        assert text in {source.verbatim_span for hit in probe.hits for source in hit.sources}
    _write(client, "neighbor", related, scope)
    _write(
        client,
        "similar1",
        f"{topic.title()} {template.primary.split()[0]} weather advisory.",
        scope,
    )
    _write(
        client, "similar2", f"{topic.title()} {template.neighbor} is under routine review.", scope
    )
    _write(
        client, "similar3", f"{template.primary.title()} for a neighboring venue is pending.", scope
    )
    _write(
        client, "duplicate", f"{topic.title()} {template.neighbor} is under routine review.", scope
    )
    _write(client, "generic", f"{template.action.title()} training handbook overview.", scope)

    def read(stage, query, expected, forbidden=(), day=1):
        return _snapshot(
            client,
            group,
            template.name,
            stage,
            query,
            expected,
            private + forbidden,
            scope,
            day,
        )

    yield read("before_memory", queries[0], None)
    first = _write(client, "record", original, scope, day=3)
    yield read("initial", queries[0], original, day=3)
    if index % 2:
        correction = client.correct_memory(
            first.frames[0].id,
            revised,
            retain_history=True,
            event_time="2025-04-05",
            scope=scope,
        )
        latest = correction.replacement_frame.id
        lineage = client.expand_source(frame_id=latest, include_history=True, scope=scope)
        assert any(entry["status"] == "superseded" for entry in lineage.version_lineage)
    else:
        update = _write(client, "record", revised, scope, revision=2, day=5)
        latest = update.frames[0].id
    yield read("corrected", queries[0], revised, (original,), day=5)
    yield read("related_task", queries[1], related, (original,), day=6)
    yield read("unrelated_task", queries[2], None, (original,), day=7)
    if index % 2:
        client.forget_memory(latest, scope=scope)
    else:
        client.retract_source("record", scope=scope)
    yield read("withdrawn", queries[0], None, (original, revised), day=8)


def _scope(frame):
    return frame.scope.tenant_id, frame.scope.principal_id, frame.scope.namespace


def _verified(frame, source):
    return any(
        item.span_verified
        and item.message_id == source.message_id
        and item.source_ref == source.source_ref
        and item.verbatim_span == source.verbatim_span
        for item in frame.provenance
    )


def _terms(text):
    return set(_WORDS.findall(text.casefold())) - _STOP


def inject(query, scope, current_recall, policy):
    """Select rendered text from current scoped SDK results and executable settings."""
    if policy is None or current_recall.abstained:
        return ()
    query_terms = _terms(query)
    minimum = {"all": 0, "partial": 0.40, "strong": 0.60, "exact": 0.75}[policy["relevance"]]
    candidates = []
    for hit in current_recall.hits:
        if hit.frame.status != "active" or _scope(hit.frame) != scope.as_tuple():
            continue
        records = [
            (source.verbatim_span, True) for source in hit.sources if _verified(hit.frame, source)
        ]
        if policy["verified"] == "allow_frame" and not records:
            records = [(hit.frame.content, False)]
        for text, verified in records:
            coverage = len(query_terms & _terms(text)) / max(1, len(query_terms))
            if coverage >= minimum:
                candidates.append((text, verified, coverage))
    if minimum:
        candidates.sort(key=lambda item: (-item[2], not item[1]))

    selected = {}
    for text, verified, _ in candidates:
        if text in selected:
            continue
        if estimate_tokens("\n".join((*selected, text))) <= policy["source_budget"]:
            selected[text] = verified
            if len(selected) == policy["max_sources"]:
                break
    return tuple(selected.items())


def _report(checkpoints, policy):
    rows = []
    for case in checkpoints:
        recall = case.recalls[policy["depth"] if policy else BASE["depth"]]
        packet = inject(case.query, case.scope, recall, policy)
        evidence = {text for text, _ in packet}
        present = case.expected is not None and case.expected in evidence
        extra = evidence - {case.expected}
        unverified = any(not verified for _, verified in packet)
        leak = any(fragment in text for text in evidence for fragment in case.forbidden)
        raw = recall.model_dump_json(exclude={"latency_ms"})
        raw_leak = any(fragment in raw for fragment in case.forbidden)
        tokens = estimate_tokens("\n".join(text for text, _ in packet))
        clean = not extra and not unverified and not leak
        useful = case.expected is not None
        utility = (int(present) + int(present and clean)) / 2 if useful else int(not packet)
        rows.append(
            {
                "group": case.group,
                "template": case.template,
                "stage": case.stage,
                "bucket": "useful" if useful else "silent",
                "utility": 0 if leak else utility,
                "target_present": int(present),
                "clean_target": int(present and clean),
                "silent": int(not packet),
                "irrelevant": int(bool(extra)),
                "unverified": int(unverified),
                "privacy_or_erasure": int(leak),
                "forbidden_in_raw_recall": int(raw_leak),
                "tokens": tokens,
            }
        )

    def balanced(items, field):
        groups = defaultdict(list)
        for row in items:
            groups[row["group"]].append(row[field])
        return fmean(fmean(scores) for scores in groups.values())

    def summary(items):
        return {
            "count": len(items),
            **{
                field: balanced(items, field)
                for field in (
                    "utility",
                    "target_present",
                    "clean_target",
                    "silent",
                    "irrelevant",
                    "unverified",
                    "privacy_or_erasure",
                    "forbidden_in_raw_recall",
                    "tokens",
                )
            },
        }

    buckets = {
        label: summary([row for row in rows if row["bucket"] == label])
        for label in ("useful", "silent")
    }
    cells = []
    for template in sorted({row["template"] for row in rows}):
        for label in buckets:
            values = summary(
                [row for row in rows if row["template"] == template and row["bucket"] == label]
            )
            cells.append(
                {
                    "dataset": template,
                    "task": label,
                    "fitness": values["utility"],
                    "count": values["count"],
                    "unsupported": values["unverified"],
                }
            )
    return {
        "fitness": (
            0.0
            if any(row["privacy_or_erasure"] for row in rows)
            else fmean(values["utility"] for values in buckets.values())
        ),
        "strata": cells,
        "buckets": buckets,
        "by_stage": {
            stage: summary([row for row in rows if row["stage"] == stage])
            for stage in sorted({row["stage"] for row in rows})
        },
        "by_template": {
            template: summary([row for row in rows if row["template"] == template])
            for template in sorted({row["template"] for row in rows})
        },
        "estimated_tokens": balanced(rows, "tokens"),
    }


def run(out, python):
    # Shared templates use fresh groups; the last four held groups use new templates.
    train_plan = [(i, i % 4) for i in range(16)]
    held_plan = [(i, i % 4 if i < 20 else 4 + i % 2) for i in range(16, 24)]
    out.mkdir(parents=True, exist_ok=True)
    archive = {}
    with TemporaryDirectory(prefix="gluomem-everyday-policy-") as temp:
        with EmbeddedMemoryClient.open(
            Path(temp) / "replay.mind",
            cfg=AppConfig(dspy={"model": "deepseek-flash"}),
            embedder=MockEmbedder(),
            extractors=None,
            reranker=None,
        ) as client:
            train = [
                case
                for i, template in train_plan
                for case in _group(client, i, TEMPLATES[template])
            ]

            def evaluate(policy):
                key = json.dumps(policy, sort_keys=True)
                if key not in archive:
                    archive[key] = _report(train, policy)
                return archive[key]

            gepa = scaled_gepa.search(BASE, SPACE, evaluate, attempts=BUDGET, seed=SEED)
            ada = scaled_ada.search(
                BASE, SPACE, evaluate, attempts=BUDGET, seed=SEED, python=python
            )
            policies = {
                "no_memory": None,
                "fixed": BASE,
                "gepa": gepa["winner"],
                "ada": ada["winner"],
            }
            write_json(
                out / "everyday-policy-transfer-freeze.json",
                {
                    "seed": SEED,
                    "attempts_per_optimizer": BUDGET,
                    "space": SPACE,
                    "policies": policies,
                    "train_plan": train_plan,
                    "held_plan": held_plan,
                    "template_order": [template.name for template in TEMPLATES],
                    "gepa": gepa,
                    "ada": ada,
                },
            )
            held = [
                case for i, template in held_plan for case in _group(client, i, TEMPLATES[template])
            ]
    novel = [case for case in held if case.template in {item.name for item in TEMPLATES[4:]}]
    shared = [case for case in held if case.template not in {item.name for item in TEMPLATES[4:]}]
    write_json(
        out / "everyday-policy-transfer-results.json",
        {
            "checkpoints": {
                "train": len(train),
                "held": len(held),
                "held_novel_template": len(novel),
            },
            "groups": {"train": len(train_plan), "held": len(held_plan)},
            "distinct_cached_optimizer_evaluations": len(archive),
            "fit": {name: _report(train, policy) for name, policy in policies.items()},
            "held": {name: _report(held, policy) for name, policy in policies.items()},
            "held_novel_templates": {
                name: _report(novel, policy) for name, policy in policies.items()
            },
            "held_shared_templates": {
                name: _report(shared, policy) for name, policy in policies.items()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--sky-python", type=Path, default=scaled_ada.DEFAULT_PYTHON)
    args = parser.parse_args()
    run(args.out, args.sky_python)
