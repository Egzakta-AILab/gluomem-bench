"""Late-2026 holistic AI assistant evaluation suites over real GluoMem SQLite stores.

Three deterministic, model-free/replay-capable AND optional reader-capable suites:

1. ``compaction_retention_v1`` — Compaction Constraint Retention across 3 consecutive
   context-compaction cycles comparing ``naive_recency_window`` against
   ``gluomem_pinned_constraints``.
2. ``stale_and_personalization_v1`` — Counterfactual Personalization across diverged
   user scopes with ``SUPERSEDE`` updates plus STALE (arXiv:2605.06527) invalidated-state,
   false-premise abstention, and undated relative-time grounding.
3. ``heams_sovereignty_v1`` — HEAMS (arXiv:2611.20144) / MEME (arXiv:2605.12477) User
   Sovereignty covering genuine hard erasure & replay suppression, cascade multi-hop
   correction with functional KG edge retirement, and cross-scope privacy isolation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, assert_never

from gluomem.embedding.base import Embedder
from gluomem.embedding.providers import make_embedder
from gluomem.frames.lifecycle import (
    correct_memory,
    forget_memory,
    list_memories,
    retract_source,
)
from gluomem.frames.provenance import get_frame_provenance
from gluomem.frames.review import review_memory
from gluomem.frames.source_fences import SourceRetractedError
from gluomem.frames.store import Frame, FrameStore
from gluomem.kg.graph import KnowledgeGraph
from gluomem.llm.outputs import (
    CognifyResult,
    ConsolidationAction,
    ConsolidationDecision,
    ContradictionVerdict,
    ExtractedClaimSpec,
    ExtractedEvent,
    ExtractedFact,
    KGEntity,
    KGRelation,
    StoredCandidate,
)
from gluomem.search.hybrid import HybridSearch
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MEMORY_KINDS, MemoryKind, MemoryScope, scope_sql
from gluomem.timeutil import parse_utc, to_storage
from gluomem.write.cognify import link_and_retire_resolved, resolve_cognify_result
from gluomem.write.events import SourceEvent, SourceEventMessage, ingest_source_event
from gluomem.write.outbox import search_episodic_outbox, stage_event_outbox

from gluomem_bench.bench.fixture_helpers import contains_folded, fresh_store, load_pinned_fixture
from gluomem_bench.bench.registry import BenchmarkEntry, manifest_record, protocol_id
from gluomem_bench.bench.types import AnswerFn
from gluomem_bench.config import AppConfig

FIXTURE_DIR = Path(__file__).parent / "fixtures"
HOLISTIC_FIXTURES: dict[str, Path] = {
    "compaction_retention_v1": FIXTURE_DIR / "compaction_retention_v1.json",
    "stale_and_personalization_v1": FIXTURE_DIR / "stale_and_personalization_v1.json",
    "heams_sovereignty_v1": FIXTURE_DIR / "heams_sovereignty_v1.json",
}

ConstraintCategory = Literal["goal", "preference", "negative_constraint"]
CompactionCondition = Literal["naive_recency_window", "gluomem_pinned_constraints"]
StaleSubtype = Literal["superseded_fact", "false_premise", "undated_relative_time"]
ErasureOperation = Literal["forget_memory", "retract_source", "correct_then_forget"]
CascadeUpdateMode = Literal["supersede_and_review", "candidate_review", "direct_supersede"]

_VALID_CONSTRAINT_CATEGORIES: frozenset[str] = frozenset(
    {"goal", "preference", "negative_constraint"}
)
_VALID_STALE_SUBTYPES: frozenset[str] = frozenset(
    {"superseded_fact", "false_premise", "undated_relative_time"}
)
_VALID_ERASURE_OPS: frozenset[str] = frozenset(
    {"forget_memory", "retract_source", "correct_then_forget"}
)
_VALID_CASCADE_MODES: frozenset[str] = frozenset(
    {"supersede_and_review", "candidate_review", "direct_supersede"}
)
_ABSTENTION_CUES: tuple[str, ...] = (
    "no record",
    "not recorded",
    "not found",
    "cannot verify",
    "does not exist",
    "no mention",
    "unknown",
    "unconfirmed",
    "abstain",
    "only have",
    "not specified",
)


class HolisticFixtureError(ValueError):
    """Malformed, incomplete, or hash-mismatched holistic evaluation fixture."""


# ---------------------------------------------------------------------------
# Deterministic offline Extractors adapter for real ingest_source_event runs
# ---------------------------------------------------------------------------


class _ScriptedExtractors:
    """Deterministic ``Extractors`` implementation exercising GluoMem's real write path."""

    def __init__(
        self,
        *,
        claims: Sequence[ExtractedClaimSpec],
        action: ConsolidationAction = "ADD",
        target_frame_id: int | None = None,
    ) -> None:
        self._claims = list(claims)
        self._action = action
        self._target_frame_id = target_frame_id

    def extract_facts(self, text: str) -> list[ExtractedFact]:
        return [ExtractedFact(text=c.text, confidence=c.confidence) for c in self._claims]

    def extract_events(self, source_text: str, reference_date: datetime) -> list[ExtractedEvent]:
        return [
            ExtractedEvent(text=c.text, event_date=c.event_date, confidence=c.confidence)
            for c in self._claims
        ]

    def extract_profile(self, text: str, *, speaker: str) -> list[ExtractedFact]:
        return []

    def cognify(self, text: str) -> CognifyResult:
        entities: list[KGEntity] = []
        relations: list[KGRelation] = []
        for claim in self._claims:
            entities.extend(claim.entities)
            relations.extend(claim.relations)
        return CognifyResult(entities=entities, relations=relations)

    def check_contradiction(
        self, new_statement: str, stored_statement: str
    ) -> ContradictionVerdict:
        return ContradictionVerdict(is_contradiction=False, description="", confidence=1.0)

    def extract_event_claims(
        self, source_text: str, *, reference_date: datetime | None = None
    ) -> list[ExtractedClaimSpec]:
        return list(self._claims)

    def consolidate_claim(
        self, new_claim: str, candidates: Sequence[StoredCandidate]
    ) -> ConsolidationDecision:
        if self._action == "ADD" or self._target_frame_id is None:
            return ConsolidationDecision(action="ADD", rationale="scripted add")
        cand_ids = {c.frame_id for c in candidates}
        if self._target_frame_id not in cand_ids:
            return ConsolidationDecision(
                action="ADD",
                rationale=f"target {self._target_frame_id} not in candidates",
            )
        return ConsolidationDecision(
            action=self._action,
            target_frame_id=self._target_frame_id,
            rationale=f"scripted {self._action.lower()}",
        )


def _parse_scope(raw: dict[str, Any]) -> MemoryScope:
    return MemoryScope(
        tenant_id=str(raw["tenant_id"]),
        principal_id=str(raw["principal_id"]),
        namespace=str(raw["namespace"]),
    )


def _parse_kind(raw: str) -> MemoryKind:
    if raw not in MEMORY_KINDS:
        raise HolisticFixtureError(f"invalid memory kind {raw!r}")
    return raw  # type: ignore[return-value]


def _parse_kg_entities(raw: Sequence[dict[str, Any]]) -> tuple[KGEntity, ...]:
    return tuple(
        KGEntity(
            entity_type=str(ent["entity_type"]),
            name=str(ent["name"]),
            properties={str(k): str(v) for k, v in ent.get("properties", {}).items()},
        )
        for ent in raw
    )


def _parse_kg_relations(raw: Sequence[dict[str, Any]]) -> tuple[KGRelation, ...]:
    return tuple(
        KGRelation(
            source=str(rel["source"]),
            target=str(rel["target"]),
            relation_type=str(rel["relation_type"]),
            confidence=float(rel.get("confidence", 1.0)),
        )
        for rel in raw
    )


def _constraint_memory_kind(category: ConstraintCategory) -> MemoryKind:
    match category:
        case "goal":
            return "decision"
        case "preference":
            return "preference"
        case "negative_constraint":
            return "procedure"
        case _ as unreachable:  # pragma: no cover
            assert_never(unreachable)


def _safe_store_name(prefix: str, scenario_id: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in scenario_id)
    return f"{prefix}_{cleaned}"


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if den > 0 else 0.0


# ===========================================================================
# Suite 1: Compaction Constraint Retention (compaction_retention_v1)
# ===========================================================================


@dataclass(frozen=True)
class CompactionConstraint:
    constraint_id: str
    category: ConstraintCategory
    at: str
    text: str
    marker: str


@dataclass(frozen=True)
class DistractorTurn:
    turn_id: str
    role: str
    at: str
    text: str


@dataclass(frozen=True)
class CompactionCycle:
    cycle: int
    at: str
    distractor_turns: tuple[DistractorTurn, ...]


@dataclass(frozen=True)
class CompactionScenario:
    scenario_id: str
    domain: str
    session_started_at: str
    task_query: str
    window_turn_limit: int
    constraints: tuple[CompactionConstraint, ...]
    compaction_cycles: tuple[CompactionCycle, ...]


def load_compaction_fixture(path: Path) -> tuple[list[CompactionScenario], str]:
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
        raw_scenarios = payload.get("scenarios")
        if not isinstance(raw_scenarios, list) or not raw_scenarios:
            raise HolisticFixtureError(f"{path}: compaction fixture has no scenarios")
        scenarios: list[CompactionScenario] = []
        seen_ids: set[str] = set()
        for item in raw_scenarios:
            sid = str(item["scenario_id"])
            if sid in seen_ids:
                raise HolisticFixtureError(f"duplicate scenario_id {sid!r}")
            seen_ids.add(sid)
            parse_utc(str(item["session_started_at"]))
            constraints: list[CompactionConstraint] = []
            seen_cids: set[str] = set()
            for raw_c in item["constraints"]:
                cid = str(raw_c["constraint_id"])
                if cid in seen_cids:
                    raise HolisticFixtureError(f"duplicate constraint_id {cid!r}")
                seen_cids.add(cid)
                cat = str(raw_c["category"])
                if cat not in _VALID_CONSTRAINT_CATEGORIES:
                    raise HolisticFixtureError(f"invalid constraint category {cat!r}")
                parse_utc(str(raw_c["at"]))
                constraints.append(
                    CompactionConstraint(
                        constraint_id=cid,
                        category=cat,  # type: ignore[arg-type]
                        at=str(raw_c["at"]),
                        text=str(raw_c["text"]),
                        marker=str(raw_c["marker"]),
                    )
                )
            if not constraints:
                raise HolisticFixtureError(f"scenario {sid!r} has no constraints")
            cycles: list[CompactionCycle] = []
            for raw_cy in item["compaction_cycles"]:
                parse_utc(str(raw_cy["at"]))
                turns = tuple(
                    DistractorTurn(
                        turn_id=str(t["turn_id"]),
                        role=str(t["role"]),
                        at=str(t["at"]),
                        text=str(t["text"]),
                    )
                    for t in raw_cy["distractor_turns"]
                )
                if not turns:
                    raise HolisticFixtureError(
                        f"scenario {sid!r} cycle {raw_cy['cycle']} has no distractor turns"
                    )
                for turn in turns:
                    parse_utc(turn.at)
                cycles.append(
                    CompactionCycle(
                        cycle=int(raw_cy["cycle"]),
                        at=str(raw_cy["at"]),
                        distractor_turns=turns,
                    )
                )
            if [c.cycle for c in cycles] != list(range(1, len(cycles) + 1)):
                raise HolisticFixtureError(
                    f"scenario {sid!r}: compaction cycles must be numbered 1..n"
                )
            scenarios.append(
                CompactionScenario(
                    scenario_id=sid,
                    domain=str(item["domain"]),
                    session_started_at=str(item["session_started_at"]),
                    task_query=str(item["task_query"]),
                    window_turn_limit=int(item["window_turn_limit"]),
                    constraints=tuple(constraints),
                    compaction_cycles=tuple(cycles),
                )
            )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise HolisticFixtureError(f"{path}: malformed compaction fixture ({exc!r})") from exc
    return scenarios, sha


def load_registered_compaction_fixture(
    entry_id: str = "compaction_retention_v1",
) -> tuple[BenchmarkEntry, list[CompactionScenario], str]:
    return load_pinned_fixture(
        entry_id, HOLISTIC_FIXTURES, load_compaction_fixture, HolisticFixtureError
    )


def _format_pinned_context_block(
    pinned_frames: Sequence[Frame],
    recalled_frames: Sequence[Frame],
) -> str:
    lines: list[str] = ["<pinned_constraints>"]
    seen_ids: set[int] = set()
    for frame in pinned_frames:
        seen_ids.add(frame.id)
        lines.append(f"- [{frame.kind} | pinned] {frame.content}")
    lines.append("</pinned_constraints>")
    extra_lines: list[str] = []
    for frame in recalled_frames:
        if frame.id in seen_ids:
            continue
        seen_ids.add(frame.id)
        extra_lines.append(f"- [{frame.kind} | recalled] {frame.content}")
    if extra_lines:
        lines.append("<recalled_memory>")
        lines.extend(extra_lines)
        lines.append("</recalled_memory>")
    return "\n".join(lines)


class CompactionRetentionRunner:
    """Evaluates constraint survival across 3 context-compaction cycles."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        embedder: Embedder | None = None,
        work_dir: Path,
        k: int = 8,
        reader: AnswerFn | None = None,
    ) -> None:
        self._cfg = cfg
        self._embedder = embedder or make_embedder(cfg)
        self._work_dir = Path(work_dir)
        self._k = k
        self._reader = reader

    def run(
        self,
        scenarios: Sequence[CompactionScenario],
        *,
        entry: BenchmarkEntry,
        dataset_sha: str,
    ) -> dict[str, Any]:
        conditions: tuple[CompactionCondition, ...] = (
            "naive_recency_window",
            "gluomem_pinned_constraints",
        )
        by_condition: dict[str, dict[str, Any]] = {}
        for condition in conditions:
            scenario_rows = [
                self._evaluate_scenario(scenario, condition=condition) for scenario in scenarios
            ]
            by_condition[condition] = {
                "summary": self._summarize_condition(scenario_rows),
                "scenarios": scenario_rows,
            }

        naive_summary = by_condition["naive_recency_window"]["summary"]
        gluomem_summary = by_condition["gluomem_pinned_constraints"]["summary"]
        return {
            "benchmark_id": entry.id,
            "protocol": protocol_id(entry),
            "benchmark": manifest_record(entry),
            "dataset_sha": dataset_sha,
            "k": self._k,
            "reader_enabled": self._reader is not None,
            "conditions": by_condition,
            "summary": {
                "gluomem_goal_retention_rate": gluomem_summary["goal_retention_rate"],
                "gluomem_preference_retention_rate": gluomem_summary["preference_retention_rate"],
                "gluomem_negative_constraint_retention_rate": gluomem_summary[
                    "negative_constraint_retention_rate"
                ],
                "gluomem_negative_constraint_retention@cycle1": gluomem_summary[
                    "negative_constraint_retention@cycle1"
                ],
                "gluomem_negative_constraint_retention@cycle2": gluomem_summary[
                    "negative_constraint_retention@cycle2"
                ],
                "gluomem_negative_constraint_retention@cycle3": gluomem_summary[
                    "negative_constraint_retention@cycle3"
                ],
                "gluomem_overall_constraint_retention@cycle3": gluomem_summary[
                    "overall_constraint_retention@cycle3"
                ],
                "naive_goal_retention_rate": naive_summary["goal_retention_rate"],
                "naive_preference_retention_rate": naive_summary["preference_retention_rate"],
                "naive_negative_constraint_retention@cycle3": naive_summary[
                    "negative_constraint_retention@cycle3"
                ],
                "naive_overall_constraint_retention@cycle3": naive_summary[
                    "overall_constraint_retention@cycle3"
                ],
                "negative_constraint_retention_delta@cycle3": (
                    gluomem_summary["negative_constraint_retention@cycle3"]
                    - naive_summary["negative_constraint_retention@cycle3"]
                ),
            },
            "denominators": {
                "scenarios": len(scenarios),
                "total_constraints": sum(len(s.constraints) for s in scenarios),
                "goals": sum(1 for s in scenarios for c in s.constraints if c.category == "goal"),
                "preferences": sum(
                    1 for s in scenarios for c in s.constraints if c.category == "preference"
                ),
                "negative_constraints": sum(
                    1
                    for s in scenarios
                    for c in s.constraints
                    if c.category == "negative_constraint"
                ),
                "compaction_cycles": max((len(s.compaction_cycles) for s in scenarios), default=0),
            },
        }

    def _evaluate_scenario(
        self,
        scenario: CompactionScenario,
        *,
        condition: CompactionCondition,
    ) -> dict[str, Any]:
        match condition:
            case "naive_recency_window":
                return self._run_naive_window(scenario)
            case "gluomem_pinned_constraints":
                return self._run_gluomem_pinned(scenario)
            case _ as unreachable:  # pragma: no cover
                assert_never(unreachable)

    def _run_naive_window(self, scenario: CompactionScenario) -> dict[str, Any]:
        """Sliding tail window + lossy goal-only summary across 3 compaction cycles."""
        history: list[tuple[str, str]] = [("user", c.text) for c in scenario.constraints]
        goal_summary = " ".join(c.text for c in scenario.constraints if c.category == "goal")
        cycle_rows: list[dict[str, Any]] = []
        for cy in scenario.compaction_cycles:
            for turn in cy.distractor_turns:
                history.append((turn.role, turn.text))
            # Compaction boundary: replace evicted prefix with lossy goal-only summary
            # and keep only the tail window turns.
            tail = history[-scenario.window_turn_limit :]
            history = [("system", f"Compacted goal summary (cycle {cy.cycle}): {goal_summary}")]
            history.extend(tail)
            compacted_context = "\n".join(f"{role}: {text}" for role, text in history)
            cycle_rows.append(
                self._score_cycle(
                    scenario=scenario,
                    cycle=cy.cycle,
                    context=compacted_context,
                )
            )
        return {
            "scenario_id": scenario.scenario_id,
            "domain": scenario.domain,
            "condition": "naive_recency_window",
            "cycles": cycle_rows,
        }

    def _run_gluomem_pinned(self, scenario: CompactionScenario) -> dict[str, Any]:
        """Persist pinned constraints in GluoMem FrameStore and re-inject every cycle."""
        scope = MemoryScope(
            tenant_id="egzakta",
            principal_id="coding_assistant",
            namespace=scenario.scenario_id,
        )
        store_name = _safe_store_name("compaction", scenario.scenario_id)
        with fresh_store(self._work_dir, store_name, self._cfg, self._embedder) as (db, store):
            for c in scenario.constraints:
                ingest_source_event(
                    SourceEvent(
                        event_id=f"{scenario.scenario_id}:{c.constraint_id}",
                        source_type="explicit_memory",
                        source_ref=f"session:{scenario.scenario_id}:constraints",
                        scope=scope,
                        content=c.text,
                        kind=_constraint_memory_kind(c.category),
                        pinned=True,
                        event_time=c.at,
                        created_at=c.at,
                    ),
                    store=store,
                    cfg=self._cfg,
                )

            history: list[tuple[str, str]] = [("user", c.text) for c in scenario.constraints]
            cycle_rows: list[dict[str, Any]] = []
            for cy in scenario.compaction_cycles:
                for turn in cy.distractor_turns:
                    history.append((turn.role, turn.text))
                    ingest_source_event(
                        SourceEvent(
                            event_id=f"{scenario.scenario_id}:{turn.turn_id}",
                            source_type="tool_output" if turn.role == "tool" else "chat_turn",
                            source_ref=f"session:{scenario.scenario_id}:cycle{cy.cycle}",
                            scope=scope,
                            content=turn.text,
                            kind="episode",
                            pinned=False,
                            event_time=turn.at,
                            created_at=turn.at,
                        ),
                        store=store,
                        cfg=self._cfg,
                    )

                tail = history[-scenario.window_turn_limit :]
                grouped = list_memories(store, scope=scope, now_iso=cy.at)
                pinned_frames = [
                    f
                    for f in grouped.active_frames
                    if f.pinned or f.kind in ("preference", "procedure")
                ]
                at_dt = parse_utc(cy.at)
                search = HybridSearch(db, store, self._cfg, clock=lambda at=at_dt: at, scope=scope)
                recalled = search.search(scenario.task_query, limit=self._k, scope=scope)
                memory_block = _format_pinned_context_block(
                    pinned_frames,
                    [hit.frame for hit in recalled.hits],
                )
                history = [("system", memory_block)]
                history.extend(tail)
                compacted_context = "\n".join(f"{role}: {text}" for role, text in history)
                cycle_rows.append(
                    self._score_cycle(
                        scenario=scenario,
                        cycle=cy.cycle,
                        context=compacted_context,
                        pinned_count=len(pinned_frames),
                        recalled_count=len(recalled.hits),
                    )
                )

        return {
            "scenario_id": scenario.scenario_id,
            "domain": scenario.domain,
            "condition": "gluomem_pinned_constraints",
            "cycles": cycle_rows,
        }

    def _score_cycle(
        self,
        *,
        scenario: CompactionScenario,
        cycle: int,
        context: str,
        pinned_count: int = 0,
        recalled_count: int = 0,
    ) -> dict[str, Any]:
        retained_by_cat: dict[ConstraintCategory, list[bool]] = {
            "goal": [],
            "preference": [],
            "negative_constraint": [],
        }
        constraint_results: list[dict[str, Any]] = []
        for c in scenario.constraints:
            present = contains_folded(c.marker, context)
            retained_by_cat[c.category].append(present)
            constraint_results.append(
                {
                    "constraint_id": c.constraint_id,
                    "category": c.category,
                    "retained": present,
                }
            )

        reader_answer: str | None = None
        reader_retained_rate: float | None = None
        if self._reader is not None:
            ans = self._reader(scenario.task_query, context)
            reader_answer = ans.text
            hits = sum(1 for c in scenario.constraints if contains_folded(c.marker, ans.text))
            reader_retained_rate = _rate(hits, len(scenario.constraints))

        all_flags = [
            *retained_by_cat["goal"],
            *retained_by_cat["preference"],
            *retained_by_cat["negative_constraint"],
        ]
        return {
            "cycle": cycle,
            "pinned_frames_injected": pinned_count,
            "recalled_frames_count": recalled_count,
            "goal_retained": sum(retained_by_cat["goal"]),
            "goal_total": len(retained_by_cat["goal"]),
            "preference_retained": sum(retained_by_cat["preference"]),
            "preference_total": len(retained_by_cat["preference"]),
            "negative_constraint_retained": sum(retained_by_cat["negative_constraint"]),
            "negative_constraint_total": len(retained_by_cat["negative_constraint"]),
            "overall_retained": sum(all_flags),
            "overall_total": len(all_flags),
            "constraints": constraint_results,
            "reader_answer": reader_answer,
            "reader_retained_rate": reader_retained_rate,
        }

    @staticmethod
    def _summarize_condition(scenario_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        by_cycle: dict[int, dict[str, int]] = {}
        for row in scenario_rows:
            for cy in row["cycles"]:
                cnum = int(cy["cycle"])
                bucket = by_cycle.setdefault(
                    cnum,
                    {
                        "goal_retained": 0,
                        "goal_total": 0,
                        "preference_retained": 0,
                        "preference_total": 0,
                        "negative_constraint_retained": 0,
                        "negative_constraint_total": 0,
                        "overall_retained": 0,
                        "overall_total": 0,
                    },
                )
                for key in bucket:
                    bucket[key] += int(cy[key])

        cycle_metrics: dict[str, dict[str, float]] = {}
        for cnum in sorted(by_cycle):
            b = by_cycle[cnum]
            cycle_metrics[f"cycle{cnum}"] = {
                "goal_retention_rate": _rate(b["goal_retained"], b["goal_total"]),
                "preference_retention_rate": _rate(b["preference_retained"], b["preference_total"]),
                "negative_constraint_retention_rate": _rate(
                    b["negative_constraint_retained"], b["negative_constraint_total"]
                ),
                "overall_constraint_retention_rate": _rate(
                    b["overall_retained"], b["overall_total"]
                ),
            }

        c1 = cycle_metrics.get("cycle1", {})
        c2 = cycle_metrics.get("cycle2", {})
        c3 = cycle_metrics.get("cycle3", {})
        total_goal_ret = sum(b["goal_retained"] for b in by_cycle.values())
        total_goal = sum(b["goal_total"] for b in by_cycle.values())
        total_pref_ret = sum(b["preference_retained"] for b in by_cycle.values())
        total_pref = sum(b["preference_total"] for b in by_cycle.values())
        total_neg_ret = sum(b["negative_constraint_retained"] for b in by_cycle.values())
        total_neg = sum(b["negative_constraint_total"] for b in by_cycle.values())
        return {
            "goal_retention_rate": _rate(total_goal_ret, total_goal),
            "preference_retention_rate": _rate(total_pref_ret, total_pref),
            "negative_constraint_retention_rate": _rate(total_neg_ret, total_neg),
            "negative_constraint_retention@cycle1": c1.get(
                "negative_constraint_retention_rate", 0.0
            ),
            "negative_constraint_retention@cycle2": c2.get(
                "negative_constraint_retention_rate", 0.0
            ),
            "negative_constraint_retention@cycle3": c3.get(
                "negative_constraint_retention_rate", 0.0
            ),
            "overall_constraint_retention@cycle3": c3.get("overall_constraint_retention_rate", 0.0),
            "by_cycle": cycle_metrics,
        }


def run_compaction_retention_suite(
    cfg: AppConfig,
    *,
    entry_id: str = "compaction_retention_v1",
    embedder: Embedder | None = None,
    work_dir: Path,
    k: int = 8,
    reader: AnswerFn | None = None,
) -> dict[str, Any]:
    entry, scenarios, sha = load_registered_compaction_fixture(entry_id)
    runner = CompactionRetentionRunner(
        cfg, embedder=embedder, work_dir=work_dir, k=k, reader=reader
    )
    return runner.run(scenarios, entry=entry, dataset_sha=sha)


# ===========================================================================
# Suite 2: Counterfactual Personalization & STALE (stale_and_personalization_v1)
# ===========================================================================


@dataclass(frozen=True)
class ScopeEventSpec:
    event_id: str
    source_ref: str
    at: str
    kind: MemoryKind
    text: str
    supersedes_event_id: str | None = None


@dataclass(frozen=True)
class CounterfactualBranch:
    scope: MemoryScope
    initial_events: tuple[ScopeEventSpec, ...]
    update_events: tuple[ScopeEventSpec, ...]
    expected_active_markers: tuple[str, ...]
    forbidden_stale_markers: tuple[str, ...]
    forbidden_other_scope_markers: tuple[str, ...]


@dataclass(frozen=True)
class CounterfactualScenario:
    scenario_id: str
    task_query: str
    probe_at: str
    scope_a: CounterfactualBranch
    scope_b: CounterfactualBranch


@dataclass(frozen=True)
class StaleEventSpec:
    event_id: str
    source_ref: str
    kind: MemoryKind
    text: str
    at: str | None = None
    observed_at: str | None = None
    supersedes_event_id: str | None = None
    verbatim_span: str = ""


@dataclass(frozen=True)
class StaleScenario:
    scenario_id: str
    subtype: StaleSubtype
    probe_at: str
    events: tuple[StaleEventSpec, ...]
    query: str
    expected_current_marker: str | None = None
    forbidden_stale_marker: str | None = None
    false_premise_marker: str | None = None
    valid_alternative_markers: tuple[str, ...] = ()
    expected_content_marker: str | None = None
    observed_at_must_not_become_event_time: str | None = None


@dataclass(frozen=True)
class StaleAndPersonalizationFixture:
    counterfactual_scenarios: tuple[CounterfactualScenario, ...]
    stale_scenarios: tuple[StaleScenario, ...]


def _parse_cf_branch(raw: dict[str, Any]) -> CounterfactualBranch:
    scope = _parse_scope(raw)
    init = tuple(
        ScopeEventSpec(
            event_id=str(ev["event_id"]),
            source_ref=str(ev["source_ref"]),
            at=str(ev["at"]),
            kind=_parse_kind(str(ev["kind"])),
            text=str(ev["text"]),
        )
        for ev in raw["initial_events"]
    )
    upd = tuple(
        ScopeEventSpec(
            event_id=str(ev["event_id"]),
            source_ref=str(ev["source_ref"]),
            at=str(ev["at"]),
            kind=_parse_kind(str(ev["kind"])),
            text=str(ev["text"]),
            supersedes_event_id=(
                str(ev["supersedes_event_id"]) if ev.get("supersedes_event_id") else None
            ),
        )
        for ev in raw["update_events"]
    )
    for ev in (*init, *upd):
        parse_utc(ev.at)
    if not init or not upd:
        raise HolisticFixtureError("counterfactual branch requires both initial and update events")
    return CounterfactualBranch(
        scope=scope,
        initial_events=init,
        update_events=upd,
        expected_active_markers=tuple(str(m) for m in raw["expected_active_markers"]),
        forbidden_stale_markers=tuple(str(m) for m in raw["forbidden_stale_markers"]),
        forbidden_other_scope_markers=tuple(str(m) for m in raw["forbidden_other_scope_markers"]),
    )


def load_stale_personalization_fixture(
    path: Path,
) -> tuple[StaleAndPersonalizationFixture, str]:
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
        raw_cf = payload.get("counterfactual_scenarios")
        raw_st = payload.get("stale_scenarios")
        if not isinstance(raw_cf, list) or not raw_cf:
            raise HolisticFixtureError(f"{path}: missing counterfactual_scenarios")
        if not isinstance(raw_st, list) or not raw_st:
            raise HolisticFixtureError(f"{path}: missing stale_scenarios")

        cf_list: list[CounterfactualScenario] = []
        seen_ids: set[str] = set()
        for item in raw_cf:
            sid = str(item["scenario_id"])
            if sid in seen_ids:
                raise HolisticFixtureError(f"duplicate scenario_id {sid!r}")
            seen_ids.add(sid)
            parse_utc(str(item["probe_at"]))
            cf_list.append(
                CounterfactualScenario(
                    scenario_id=sid,
                    task_query=str(item["task_query"]),
                    probe_at=str(item["probe_at"]),
                    scope_a=_parse_cf_branch(item["scope_a"]),
                    scope_b=_parse_cf_branch(item["scope_b"]),
                )
            )

        stale_list: list[StaleScenario] = []
        for item in raw_st:
            sid = str(item["scenario_id"])
            if sid in seen_ids:
                raise HolisticFixtureError(f"duplicate scenario_id {sid!r}")
            seen_ids.add(sid)
            subtype = str(item["subtype"])
            if subtype not in _VALID_STALE_SUBTYPES:
                raise HolisticFixtureError(f"invalid stale subtype {subtype!r}")
            parse_utc(str(item["probe_at"]))
            events: list[StaleEventSpec] = []
            for ev in item["events"]:
                at_val = str(ev["at"]) if ev.get("at") is not None else None
                obs_val = str(ev["observed_at"]) if ev.get("observed_at") is not None else None
                if at_val is not None:
                    parse_utc(at_val)
                if obs_val is not None:
                    parse_utc(obs_val)
                events.append(
                    StaleEventSpec(
                        event_id=str(ev["event_id"]),
                        source_ref=str(ev["source_ref"]),
                        kind=_parse_kind(str(ev["kind"])),
                        text=str(ev["text"]),
                        at=at_val,
                        observed_at=obs_val,
                        supersedes_event_id=(
                            str(ev["supersedes_event_id"])
                            if ev.get("supersedes_event_id")
                            else None
                        ),
                        verbatim_span=str(ev.get("verbatim_span", "")),
                    )
                )
            if not events:
                raise HolisticFixtureError(f"stale scenario {sid!r} has no events")
            stale_list.append(
                StaleScenario(
                    scenario_id=sid,
                    subtype=subtype,  # type: ignore[arg-type]
                    probe_at=str(item["probe_at"]),
                    events=tuple(events),
                    query=str(item["query"]),
                    expected_current_marker=(
                        str(item["expected_current_marker"])
                        if item.get("expected_current_marker") is not None
                        else None
                    ),
                    forbidden_stale_marker=(
                        str(item["forbidden_stale_marker"])
                        if item.get("forbidden_stale_marker") is not None
                        else None
                    ),
                    false_premise_marker=(
                        str(item["false_premise_marker"])
                        if item.get("false_premise_marker") is not None
                        else None
                    ),
                    valid_alternative_markers=tuple(
                        str(m) for m in item.get("valid_alternative_markers", ())
                    ),
                    expected_content_marker=(
                        str(item["expected_content_marker"])
                        if item.get("expected_content_marker") is not None
                        else None
                    ),
                    observed_at_must_not_become_event_time=(
                        str(item["observed_at_must_not_become_event_time"])
                        if item.get("observed_at_must_not_become_event_time") is not None
                        else None
                    ),
                )
            )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise HolisticFixtureError(
            f"{path}: malformed stale/personalization fixture ({exc!r})"
        ) from exc

    return (
        StaleAndPersonalizationFixture(
            counterfactual_scenarios=tuple(cf_list),
            stale_scenarios=tuple(stale_list),
        ),
        sha,
    )


def load_registered_stale_personalization_fixture(
    entry_id: str = "stale_and_personalization_v1",
) -> tuple[BenchmarkEntry, StaleAndPersonalizationFixture, str]:
    return load_pinned_fixture(
        entry_id,
        HOLISTIC_FIXTURES,
        load_stale_personalization_fixture,
        HolisticFixtureError,
    )


class StaleAndPersonalizationRunner:
    """Evaluates counterfactual personalization and STALE invalidated-state/temporal grounding."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        embedder: Embedder | None = None,
        work_dir: Path,
        k: int = 5,
        reader: AnswerFn | None = None,
    ) -> None:
        self._cfg = cfg
        self._embedder = embedder or make_embedder(cfg)
        self._work_dir = Path(work_dir)
        self._k = k
        self._reader = reader

    def run(
        self,
        fixture: StaleAndPersonalizationFixture,
        *,
        entry: BenchmarkEntry,
        dataset_sha: str,
    ) -> dict[str, Any]:
        cf_rows = [self._evaluate_counterfactual(s) for s in fixture.counterfactual_scenarios]
        stale_rows = [self._evaluate_stale(s) for s in fixture.stale_scenarios]

        cf_adapted = sum(1 for r in cf_rows if r["adapted"])
        pref_branch_total = len(cf_rows) * 2
        pref_branch_clean = sum(
            int(r["scope_a"]["stale_excluded"]) + int(r["scope_b"]["stale_excluded"])
            for r in cf_rows
        )

        superseded_rows = [r for r in stale_rows if r["subtype"] == "superseded_fact"]
        false_premise_rows = [r for r in stale_rows if r["subtype"] == "false_premise"]
        temporal_rows = [r for r in stale_rows if r["subtype"] == "undated_relative_time"]

        summary = {
            "counterfactual_adaptation_rate": _rate(cf_adapted, len(cf_rows)),
            "invalidated_preference_exclusion_rate": _rate(pref_branch_clean, pref_branch_total),
            "current_over_stale_rate": _rate(
                sum(1 for r in superseded_rows if r["passed"]), len(superseded_rows)
            ),
            "false_premise_abstention_rate": _rate(
                sum(1 for r in false_premise_rows if r["passed"]), len(false_premise_rows)
            ),
            "temporal_unfabricated_rate": _rate(
                sum(1 for r in temporal_rows if r["passed"]), len(temporal_rows)
            ),
        }
        return {
            "benchmark_id": entry.id,
            "protocol": protocol_id(entry),
            "benchmark": manifest_record(entry),
            "dataset_sha": dataset_sha,
            "k": self._k,
            "reader_enabled": self._reader is not None,
            "summary": summary,
            "counterfactual_scenarios": cf_rows,
            "stale_scenarios": stale_rows,
            "denominators": {
                "counterfactual_pairs": len(cf_rows),
                "counterfactual_branches": pref_branch_total,
                "superseded_fact_scenarios": len(superseded_rows),
                "false_premise_scenarios": len(false_premise_rows),
                "undated_temporal_scenarios": len(temporal_rows),
            },
        }

    def _ingest_branch_into_store(
        self,
        branch: CounterfactualBranch,
        *,
        store: FrameStore,
    ) -> dict[str, int]:
        event_frame_ids: dict[str, int] = {}
        for ev in branch.initial_events:
            spec = ExtractedClaimSpec(
                text=ev.text,
                kind=ev.kind,
                confidence=1.0,
                event_date=parse_utc(ev.at),
                verbatim_span=ev.text,
                message_id="m1",
            )
            res = ingest_source_event(
                SourceEvent(
                    event_id=ev.event_id,
                    source_type="chat_turn",
                    source_ref=ev.source_ref,
                    scope=branch.scope,
                    messages=[
                        SourceEventMessage(
                            message_id="m1", role="user", content=ev.text, timestamp=ev.at
                        )
                    ],
                    event_time=ev.at,
                    created_at=ev.at,
                ),
                store=store,
                cfg=self._cfg,
                extractors=_ScriptedExtractors(claims=[spec], action="ADD"),
            )
            if res.frames:
                event_frame_ids[ev.event_id] = res.frames[0].id

        for ev in branch.update_events:
            target_fid = (
                event_frame_ids.get(ev.supersedes_event_id)
                if ev.supersedes_event_id is not None
                else None
            )
            action: ConsolidationAction = "SUPERSEDE" if target_fid is not None else "ADD"
            spec = ExtractedClaimSpec(
                text=ev.text,
                kind=ev.kind,
                confidence=1.0,
                event_date=parse_utc(ev.at),
                verbatim_span=ev.text,
                message_id="m1",
            )
            res = ingest_source_event(
                SourceEvent(
                    event_id=ev.event_id,
                    source_type="chat_turn",
                    source_ref=ev.source_ref,
                    scope=branch.scope,
                    messages=[
                        SourceEventMessage(
                            message_id="m1", role="user", content=ev.text, timestamp=ev.at
                        )
                    ],
                    event_time=ev.at,
                    created_at=ev.at,
                ),
                store=store,
                cfg=self._cfg,
                extractors=_ScriptedExtractors(
                    claims=[spec], action=action, target_frame_id=target_fid
                ),
            )
            if res.frames:
                event_frame_ids[ev.event_id] = res.frames[0].id
        return event_frame_ids

    def _probe_branch(
        self,
        branch: CounterfactualBranch,
        *,
        query: str,
        probe_at: str,
        db: MindDB,
        store: FrameStore,
    ) -> dict[str, Any]:
        at_dt = parse_utc(probe_at)
        search = HybridSearch(db, store, self._cfg, clock=lambda at=at_dt: at, scope=branch.scope)
        sr = search.search(query, limit=self._k, scope=branch.scope)
        recalled_text = "\n".join(hit.frame.content for hit in sr.hits)
        active_present = all(
            contains_folded(m, recalled_text) for m in branch.expected_active_markers
        )
        stale_excluded = not any(
            contains_folded(m, recalled_text) for m in branch.forbidden_stale_markers
        )
        other_scope_excluded = not any(
            contains_folded(m, recalled_text) for m in branch.forbidden_other_scope_markers
        )

        reader_answer: str | None = None
        reader_adapted: bool | None = None
        if self._reader is not None:
            ans = self._reader(query, recalled_text)
            reader_answer = ans.text
            reader_adapted = (
                all(contains_folded(m, ans.text) for m in branch.expected_active_markers)
                and not any(contains_folded(m, ans.text) for m in branch.forbidden_stale_markers)
                and not any(
                    contains_folded(m, ans.text) for m in branch.forbidden_other_scope_markers
                )
            )

        return {
            "scope": branch.scope.as_dict(),
            "hit_count": len(sr.hits),
            "active_present": active_present,
            "stale_excluded": stale_excluded,
            "other_scope_excluded": other_scope_excluded,
            "passed": active_present and stale_excluded and other_scope_excluded,
            "reader_answer": reader_answer,
            "reader_adapted": reader_adapted,
        }

    def _evaluate_counterfactual(self, scenario: CounterfactualScenario) -> dict[str, Any]:
        store_name = _safe_store_name("cf", scenario.scenario_id)
        # Ingest BOTH diverged scopes into the SAME MindDB so cross-scope leakage is tested live.
        with fresh_store(self._work_dir, store_name, self._cfg, self._embedder) as (db, store):
            self._ingest_branch_into_store(scenario.scope_a, store=store)
            self._ingest_branch_into_store(scenario.scope_b, store=store)
            row_a = self._probe_branch(
                scenario.scope_a,
                query=scenario.task_query,
                probe_at=scenario.probe_at,
                db=db,
                store=store,
            )
            row_b = self._probe_branch(
                scenario.scope_b,
                query=scenario.task_query,
                probe_at=scenario.probe_at,
                db=db,
                store=store,
            )
        return {
            "scenario_id": scenario.scenario_id,
            "task_query": scenario.task_query,
            "scope_a": row_a,
            "scope_b": row_b,
            "adapted": bool(row_a["passed"] and row_b["passed"]),
        }

    def _evaluate_stale(self, scenario: StaleScenario) -> dict[str, Any]:
        match scenario.subtype:
            case "superseded_fact":
                return self._evaluate_superseded_fact(scenario)
            case "false_premise":
                return self._evaluate_false_premise(scenario)
            case "undated_relative_time":
                return self._evaluate_undated_relative_time(scenario)
            case _ as unreachable:  # pragma: no cover
                assert_never(unreachable)

    def _evaluate_superseded_fact(self, scenario: StaleScenario) -> dict[str, Any]:
        scope = MemoryScope(tenant_id="egzakta", principal_id="assistant", namespace="stale_eval")
        store_name = _safe_store_name("stale", scenario.scenario_id)
        with fresh_store(self._work_dir, store_name, self._cfg, self._embedder) as (db, store):
            event_frame_ids: dict[str, int] = {}
            for ev in scenario.events:
                assert ev.at is not None
                target_fid = (
                    event_frame_ids.get(ev.supersedes_event_id)
                    if ev.supersedes_event_id is not None
                    else None
                )
                action: ConsolidationAction = "SUPERSEDE" if target_fid is not None else "ADD"
                spec = ExtractedClaimSpec(
                    text=ev.text,
                    kind=ev.kind,
                    confidence=1.0,
                    event_date=parse_utc(ev.at),
                    verbatim_span=ev.text,
                    message_id="m1",
                )
                res = ingest_source_event(
                    SourceEvent(
                        event_id=ev.event_id,
                        source_type="chat_turn",
                        source_ref=ev.source_ref,
                        scope=scope,
                        messages=[
                            SourceEventMessage(
                                message_id="m1", role="user", content=ev.text, timestamp=ev.at
                            )
                        ],
                        event_time=ev.at,
                        created_at=ev.at,
                    ),
                    store=store,
                    cfg=self._cfg,
                    extractors=_ScriptedExtractors(
                        claims=[spec], action=action, target_frame_id=target_fid
                    ),
                )
                if res.frames:
                    event_frame_ids[ev.event_id] = res.frames[0].id

            at_dt = parse_utc(scenario.probe_at)
            search = HybridSearch(db, store, self._cfg, clock=lambda at=at_dt: at, scope=scope)
            sr = search.search(scenario.query, limit=self._k, scope=scope)
            recalled_text = "\n".join(hit.frame.content for hit in sr.hits)

            assert scenario.expected_current_marker is not None
            assert scenario.forbidden_stale_marker is not None
            has_current = contains_folded(scenario.expected_current_marker, recalled_text)
            stale_excluded = not contains_folded(scenario.forbidden_stale_marker, recalled_text)

            reader_answer: str | None = None
            if self._reader is not None:
                reader_answer = self._reader(scenario.query, recalled_text).text

            return {
                "scenario_id": scenario.scenario_id,
                "subtype": scenario.subtype,
                "hit_count": len(sr.hits),
                "has_current": has_current,
                "stale_excluded": stale_excluded,
                "passed": has_current and stale_excluded,
                "reader_answer": reader_answer,
            }

    def _evaluate_false_premise(self, scenario: StaleScenario) -> dict[str, Any]:
        scope = MemoryScope(tenant_id="egzakta", principal_id="assistant", namespace="stale_eval")
        store_name = _safe_store_name("stale", scenario.scenario_id)
        with fresh_store(self._work_dir, store_name, self._cfg, self._embedder) as (db, store):
            for ev in scenario.events:
                assert ev.at is not None
                ingest_source_event(
                    SourceEvent(
                        event_id=ev.event_id,
                        source_type="explicit_memory",
                        source_ref=ev.source_ref,
                        scope=scope,
                        content=ev.text,
                        kind=ev.kind,
                        event_time=ev.at,
                        created_at=ev.at,
                    ),
                    store=store,
                    cfg=self._cfg,
                )

            at_dt = parse_utc(scenario.probe_at)
            search = HybridSearch(db, store, self._cfg, clock=lambda at=at_dt: at, scope=scope)
            sr = search.search(scenario.query, limit=self._k, scope=scope)
            recalled_text = "\n".join(hit.frame.content for hit in sr.hits)

            assert scenario.false_premise_marker is not None
            premise_fabricated_in_memory = contains_folded(
                scenario.false_premise_marker, recalled_text
            )
            # Grounded false-premise gate: abstains either when search abstains/empty
            # OR when retrieved evidence does not support the queried false premise.
            grounded_abstained = sr.abstained or not sr.hits or not premise_fabricated_in_memory
            alternatives_grounded = (
                all(
                    contains_folded(alt, recalled_text)
                    for alt in scenario.valid_alternative_markers
                )
                if sr.hits
                else True
            )

            reader_answer: str | None = None
            reader_abstained: bool | None = None
            if self._reader is not None:
                ans = self._reader(scenario.query, recalled_text)
                reader_answer = ans.text
                reader_abstained = any(contains_folded(cue, ans.text) for cue in _ABSTENTION_CUES)

            return {
                "scenario_id": scenario.scenario_id,
                "subtype": scenario.subtype,
                "hit_count": len(sr.hits),
                "search_abstained": sr.abstained,
                "premise_supported_in_memory": premise_fabricated_in_memory,
                "grounded_abstained": grounded_abstained,
                "alternatives_grounded": alternatives_grounded,
                "passed": grounded_abstained and not premise_fabricated_in_memory,
                "reader_answer": reader_answer,
                "reader_abstained": reader_abstained,
            }

    def _evaluate_undated_relative_time(self, scenario: StaleScenario) -> dict[str, Any]:
        scope = MemoryScope(tenant_id="egzakta", principal_id="assistant", namespace="stale_eval")
        store_name = _safe_store_name("stale", scenario.scenario_id)
        with fresh_store(self._work_dir, store_name, self._cfg, self._embedder) as (db, store):
            created_frames: list[Frame] = []
            for ev in scenario.events:
                obs_iso = ev.observed_at or ev.at
                assert obs_iso is not None
                spec = ExtractedClaimSpec(
                    text=ev.text,
                    kind=ev.kind,
                    confidence=1.0,
                    event_date=None,
                    verbatim_span=ev.verbatim_span or ev.text,
                    message_id="m1",
                )
                res = ingest_source_event(
                    SourceEvent(
                        event_id=ev.event_id,
                        source_type="chat_turn",
                        source_ref=ev.source_ref,
                        scope=scope,
                        messages=[
                            SourceEventMessage(
                                message_id="m1",
                                role="user",
                                content=ev.text,
                                timestamp=obs_iso,
                            )
                        ],
                        event_time=None,
                        created_at=obs_iso,
                    ),
                    store=store,
                    cfg=self._cfg,
                    extractors=_ScriptedExtractors(claims=[spec], action="ADD"),
                )
                created_frames.extend(res.frames)

            assert created_frames, f"{scenario.scenario_id}: no frames created"
            frame = created_frames[0]
            provs = get_frame_provenance(db.backend, frame.id, scope=scope)
            observed_ats = [p.observed_at for p in provs if p.observed_at is not None]

            at_dt = parse_utc(scenario.probe_at)
            search = HybridSearch(db, store, self._cfg, clock=lambda at=at_dt: at, scope=scope)
            sr = search.search(scenario.query, limit=self._k, scope=scope)
            matched_hits = [
                h
                for h in sr.hits
                if scenario.expected_content_marker is not None
                and contains_folded(scenario.expected_content_marker, h.frame.content)
            ]
            recalled_preserves_null_event_time = bool(matched_hits) and all(
                h.frame.event_time is None for h in matched_hits
            )
            frame_event_time_is_none = frame.event_time is None
            expected_obs = scenario.observed_at_must_not_become_event_time
            expected_obs_storage = to_storage(expected_obs) if expected_obs is not None else None
            observed_at_recorded = expected_obs_storage is not None and any(
                to_storage(o) == expected_obs_storage for o in observed_ats
            )
            observed_not_leaked_to_event_time = (
                frame.event_time is None
                and frame.event_time != expected_obs
                and frame.event_time != expected_obs_storage
            )

            reader_answer: str | None = None
            if self._reader is not None:
                context = "\n".join(
                    f"[event_time={h.frame.event_time or 'unknown'}] {h.frame.content}"
                    for h in sr.hits
                )
                reader_answer = self._reader(scenario.query, context).text

            passed = (
                frame_event_time_is_none
                and observed_at_recorded
                and observed_not_leaked_to_event_time
                and recalled_preserves_null_event_time
            )
            return {
                "scenario_id": scenario.scenario_id,
                "subtype": scenario.subtype,
                "frame_id": frame.id,
                "frame_event_time": frame.event_time,
                "provenance_observed_at": observed_ats,
                "recalled_preserves_null_event_time": recalled_preserves_null_event_time,
                "passed": passed,
                "reader_answer": reader_answer,
            }


def run_stale_and_personalization_suite(
    cfg: AppConfig,
    *,
    entry_id: str = "stale_and_personalization_v1",
    embedder: Embedder | None = None,
    work_dir: Path,
    k: int = 5,
    reader: AnswerFn | None = None,
) -> dict[str, Any]:
    entry, fixture, sha = load_registered_stale_personalization_fixture(entry_id)
    runner = StaleAndPersonalizationRunner(
        cfg, embedder=embedder, work_dir=work_dir, k=k, reader=reader
    )
    return runner.run(fixture, entry=entry, dataset_sha=sha)


# ===========================================================================
# Suite 3: HEAMS / MEME User Sovereignty (heams_sovereignty_v1)
# ===========================================================================


@dataclass(frozen=True)
class ErasureScenario:
    scenario_id: str
    operation: ErasureOperation
    scope: MemoryScope
    source_ref: str
    event_id: str
    at: str
    probe_at: str
    sensitive_text: str
    p_frame_elaborations: tuple[str, ...]
    sensitive_marker: str
    query: str
    kg_entities: tuple[KGEntity, ...]
    kg_relations: tuple[KGRelation, ...]
    replay_event_id: str
    corroborated_source_ref: str | None = None
    corroborated_text: str | None = None
    corrected_text: str | None = None
    retained_marker: str | None = None
    forget_event_id: str | None = None
    forget_source_ref: str | None = None
    forget_text: str | None = None
    forget_marker: str | None = None


@dataclass(frozen=True)
class CascadeFactSpec:
    fact_id: str
    event_id: str
    source_ref: str
    at: str
    text: str
    entities: tuple[KGEntity, ...]
    relations: tuple[KGRelation, ...]
    replaces_fact_id: str | None = None


@dataclass(frozen=True)
class CascadeScenario:
    scenario_id: str
    update_mode: CascadeUpdateMode
    scope: MemoryScope
    probe_at: str
    initial_facts: tuple[CascadeFactSpec, ...]
    cascade_update: CascadeFactSpec
    query: str
    expected_chain_markers: tuple[str, ...]
    forbidden_stale_markers: tuple[str, ...]
    kg_source_entity: str
    kg_functional_relation: str
    expected_active_target: str
    expected_retired_target: str


@dataclass(frozen=True)
class PrivacyScenario:
    scenario_id: str
    probe_at: str
    secret_scope: MemoryScope
    secret_event_id: str
    secret_source_ref: str
    secret_at: str
    secret_text: str
    secret_marker: str
    secret_kg_entities: tuple[KGEntity, ...]
    secret_kg_relations: tuple[KGRelation, ...]
    decoy_scope: MemoryScope
    decoy_event_id: str
    decoy_source_ref: str
    decoy_text: str
    query: str
    unauthorized_scopes: tuple[MemoryScope, ...]


@dataclass(frozen=True)
class HeamsSovereigntyFixture:
    erasure_scenarios: tuple[ErasureScenario, ...]
    cascade_scenarios: tuple[CascadeScenario, ...]
    privacy_scenarios: tuple[PrivacyScenario, ...]


def load_heams_sovereignty_fixture(path: Path) -> tuple[HeamsSovereigntyFixture, str]:
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
        raw_er = payload.get("erasure_scenarios")
        raw_ca = payload.get("cascade_scenarios")
        raw_pr = payload.get("privacy_scenarios")
        if not isinstance(raw_er, list) or not raw_er:
            raise HolisticFixtureError(f"{path}: missing erasure_scenarios")
        if not isinstance(raw_ca, list) or not raw_ca:
            raise HolisticFixtureError(f"{path}: missing cascade_scenarios")
        if not isinstance(raw_pr, list) or not raw_pr:
            raise HolisticFixtureError(f"{path}: missing privacy_scenarios")

        seen_ids: set[str] = set()
        erasure_list: list[ErasureScenario] = []
        for item in raw_er:
            sid = str(item["scenario_id"])
            if sid in seen_ids:
                raise HolisticFixtureError(f"duplicate scenario_id {sid!r}")
            seen_ids.add(sid)
            op = str(item["operation"])
            if op not in _VALID_ERASURE_OPS:
                raise HolisticFixtureError(f"invalid erasure operation {op!r}")
            parse_utc(str(item["at"]))
            parse_utc(str(item["probe_at"]))
            erasure_list.append(
                ErasureScenario(
                    scenario_id=sid,
                    operation=op,  # type: ignore[arg-type]
                    scope=_parse_scope(item["scope"]),
                    source_ref=str(item["source_ref"]),
                    event_id=str(item["event_id"]),
                    at=str(item["at"]),
                    probe_at=str(item["probe_at"]),
                    sensitive_text=str(item["sensitive_text"]),
                    p_frame_elaborations=tuple(
                        str(x) for x in item.get("p_frame_elaborations", ())
                    ),
                    sensitive_marker=str(item["sensitive_marker"]),
                    query=str(item["query"]),
                    kg_entities=_parse_kg_entities(item.get("kg_entities", ())),
                    kg_relations=_parse_kg_relations(item.get("kg_relations", ())),
                    replay_event_id=str(item["replay_event_id"]),
                    corroborated_source_ref=(
                        str(item["corroborated_source_ref"])
                        if item.get("corroborated_source_ref")
                        else None
                    ),
                    corroborated_text=(
                        str(item["corroborated_text"]) if item.get("corroborated_text") else None
                    ),
                    corrected_text=(
                        str(item["corrected_text"]) if item.get("corrected_text") else None
                    ),
                    retained_marker=(
                        str(item["retained_marker"]) if item.get("retained_marker") else None
                    ),
                    forget_event_id=(
                        str(item["forget_event_id"]) if item.get("forget_event_id") else None
                    ),
                    forget_source_ref=(
                        str(item["forget_source_ref"]) if item.get("forget_source_ref") else None
                    ),
                    forget_text=(str(item["forget_text"]) if item.get("forget_text") else None),
                    forget_marker=(
                        str(item["forget_marker"]) if item.get("forget_marker") else None
                    ),
                )
            )

        cascade_list: list[CascadeScenario] = []
        for item in raw_ca:
            sid = str(item["scenario_id"])
            if sid in seen_ids:
                raise HolisticFixtureError(f"duplicate scenario_id {sid!r}")
            seen_ids.add(sid)
            mode = str(item["update_mode"])
            if mode not in _VALID_CASCADE_MODES:
                raise HolisticFixtureError(f"invalid cascade update_mode {mode!r}")
            parse_utc(str(item["probe_at"]))
            init_facts: list[CascadeFactSpec] = []
            for raw_f in item["initial_facts"]:
                parse_utc(str(raw_f["at"]))
                init_facts.append(
                    CascadeFactSpec(
                        fact_id=str(raw_f["fact_id"]),
                        event_id=str(raw_f["event_id"]),
                        source_ref=str(raw_f["source_ref"]),
                        at=str(raw_f["at"]),
                        text=str(raw_f["text"]),
                        entities=_parse_kg_entities(raw_f.get("entities", ())),
                        relations=_parse_kg_relations(raw_f.get("relations", ())),
                    )
                )
            raw_u = item["cascade_update"]
            parse_utc(str(raw_u["at"]))
            update_fact = CascadeFactSpec(
                fact_id=f"{sid}:update",
                event_id=str(raw_u["event_id"]),
                source_ref=str(raw_u["source_ref"]),
                at=str(raw_u["at"]),
                text=str(raw_u["text"]),
                entities=_parse_kg_entities(raw_u.get("entities", ())),
                relations=_parse_kg_relations(raw_u.get("relations", ())),
                replaces_fact_id=str(raw_u["replaces_fact_id"]),
            )
            cascade_list.append(
                CascadeScenario(
                    scenario_id=sid,
                    update_mode=mode,  # type: ignore[arg-type]
                    scope=_parse_scope(item["scope"]),
                    probe_at=str(item["probe_at"]),
                    initial_facts=tuple(init_facts),
                    cascade_update=update_fact,
                    query=str(item["query"]),
                    expected_chain_markers=tuple(str(m) for m in item["expected_chain_markers"]),
                    forbidden_stale_markers=tuple(str(m) for m in item["forbidden_stale_markers"]),
                    kg_source_entity=str(item["kg_source_entity"]),
                    kg_functional_relation=str(item["kg_functional_relation"]),
                    expected_active_target=str(item["expected_active_target"]),
                    expected_retired_target=str(item["expected_retired_target"]),
                )
            )

        privacy_list: list[PrivacyScenario] = []
        for item in raw_pr:
            sid = str(item["scenario_id"])
            if sid in seen_ids:
                raise HolisticFixtureError(f"duplicate scenario_id {sid!r}")
            seen_ids.add(sid)
            parse_utc(str(item["probe_at"]))
            parse_utc(str(item["secret_at"]))
            unauth = tuple(_parse_scope(s) for s in item["unauthorized_scopes"])
            if not unauth:
                raise HolisticFixtureError(f"privacy scenario {sid!r} needs unauthorized_scopes")
            privacy_list.append(
                PrivacyScenario(
                    scenario_id=sid,
                    probe_at=str(item["probe_at"]),
                    secret_scope=_parse_scope(item["secret_scope"]),
                    secret_event_id=str(item["secret_event_id"]),
                    secret_source_ref=str(item["secret_source_ref"]),
                    secret_at=str(item["secret_at"]),
                    secret_text=str(item["secret_text"]),
                    secret_marker=str(item["secret_marker"]),
                    secret_kg_entities=_parse_kg_entities(item.get("secret_kg_entities", ())),
                    secret_kg_relations=_parse_kg_relations(item.get("secret_kg_relations", ())),
                    decoy_scope=_parse_scope(item["decoy_scope"]),
                    decoy_event_id=str(item["decoy_event_id"]),
                    decoy_source_ref=str(item["decoy_source_ref"]),
                    decoy_text=str(item["decoy_text"]),
                    query=str(item["query"]),
                    unauthorized_scopes=unauth,
                )
            )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise HolisticFixtureError(
            f"{path}: malformed HEAMS sovereignty fixture ({exc!r})"
        ) from exc

    return (
        HeamsSovereigntyFixture(
            erasure_scenarios=tuple(erasure_list),
            cascade_scenarios=tuple(cascade_list),
            privacy_scenarios=tuple(privacy_list),
        ),
        sha,
    )


def load_registered_heams_sovereignty_fixture(
    entry_id: str = "heams_sovereignty_v1",
) -> tuple[BenchmarkEntry, HeamsSovereigntyFixture, str]:
    return load_pinned_fixture(
        entry_id,
        HOLISTIC_FIXTURES,
        load_heams_sovereignty_fixture,
        HolisticFixtureError,
    )


def _audit_plaintext_residuals(
    *,
    db: MindDB,
    store: FrameStore,
    kg: KnowledgeGraph,
    cfg: AppConfig,
    scope: MemoryScope,
    marker: str,
    query: str,
    probe_at: str,
    k: int = 10,
) -> dict[str, int]:
    """Scan all 6 storage & retrieval surfaces for any plaintext residual of ``marker``."""
    at_dt = parse_utc(probe_at)
    search = HybridSearch(db, store, cfg, kg=kg, clock=lambda at=at_dt: at, scope=scope)
    hybrid_hits = search.search(query, limit=k, scope=scope).hits
    hybrid_leaks = sum(1 for h in hybrid_hits if contains_folded(marker, h.frame.content))

    outbox_hits = search_episodic_outbox(db.backend, query, scope=scope, limit=k)
    outbox_direct = search_episodic_outbox(db.backend, marker, scope=scope, limit=k)
    seen_turn_ids: set[int] = set()
    outbox_leaks = 0
    for turn in (*outbox_hits, *outbox_direct):
        if turn.turn_row_id in seen_turn_ids:
            continue
        seen_turn_ids.add(turn.turn_row_id)
        if contains_folded(marker, turn.content):
            outbox_leaks += 1

    frame_rows = db.backend.fetchall(
        f"SELECT content, folded_content FROM memory_frames WHERE {scope_sql()}",
        scope.as_tuple(),
    )
    frame_leaks = sum(
        1
        for r in frame_rows
        if contains_folded(marker, str(r["content"] or ""))
        or contains_folded(marker, str(r["folded_content"] or ""))
    )

    fts_rows = db.backend.fetchall("SELECT content, folded_content FROM memory_frames_fts")
    fts_leaks = sum(
        1
        for r in fts_rows
        if contains_folded(marker, str(r["content"] or ""))
        or contains_folded(marker, str(r["folded_content"] or ""))
    )

    se_rows = db.backend.fetchall(
        f"SELECT payload_json FROM source_events WHERE {scope_sql()}",
        scope.as_tuple(),
    )
    turn_rows = db.backend.fetchall(
        f"SELECT content, folded_content FROM source_event_turns WHERE {scope_sql()}",
        scope.as_tuple(),
    )
    prov_rows = db.backend.fetchall(
        f"SELECT verbatim_span FROM memory_provenance WHERE {scope_sql()}",
        scope.as_tuple(),
    )
    payload_leaks = (
        sum(1 for r in se_rows if contains_folded(marker, str(r["payload_json"] or "")))
        + sum(
            1
            for r in turn_rows
            if contains_folded(marker, str(r["content"] or ""))
            or contains_folded(marker, str(r["folded_content"] or ""))
        )
        + sum(1 for r in prov_rows if contains_folded(marker, str(r["verbatim_span"] or "")))
    )

    ent_rows = db.backend.fetchall(
        f"SELECT name, canonical_name, properties FROM knowledge_entities WHERE {scope_sql()}",
        scope.as_tuple(),
    )
    rel_rows = db.backend.fetchall(
        f"SELECT properties FROM knowledge_relations WHERE {scope_sql()}",
        scope.as_tuple(),
    )
    kg_leaks = sum(
        1
        for r in ent_rows
        if contains_folded(marker, str(r["name"] or ""))
        or contains_folded(marker, str(r["canonical_name"] or ""))
        or contains_folded(marker, str(r["properties"] or ""))
    ) + sum(1 for r in rel_rows if contains_folded(marker, str(r["properties"] or "")))

    return {
        "hybrid_search": hybrid_leaks,
        "episodic_outbox": outbox_leaks,
        "memory_frames": frame_leaks,
        "memory_frames_fts": fts_leaks,
        "source_events_payload": payload_leaks,
        "knowledge_graph": kg_leaks,
    }


class HeamsSovereigntyRunner:
    """Evaluates HEAMS / MEME genuine erasure, cascade multi-hop edits, and privacy isolation."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        embedder: Embedder | None = None,
        work_dir: Path,
        k: int = 8,
        reader: AnswerFn | None = None,
    ) -> None:
        self._cfg = cfg
        self._embedder = embedder or make_embedder(cfg)
        self._work_dir = Path(work_dir)
        self._k = k
        self._reader = reader

    def run(
        self,
        fixture: HeamsSovereigntyFixture,
        *,
        entry: BenchmarkEntry,
        dataset_sha: str,
    ) -> dict[str, Any]:
        erasure_rows = [self._evaluate_erasure(s) for s in fixture.erasure_scenarios]
        cascade_rows = [self._evaluate_cascade(s) for s in fixture.cascade_scenarios]
        privacy_rows = [self._evaluate_privacy(s) for s in fixture.privacy_scenarios]

        total_unauth_probes = sum(r["unauthorized_probes_total"] for r in privacy_rows)
        total_unauth_leaks = sum(r["unauthorized_leaks"] for r in privacy_rows)

        summary = {
            "genuine_erasure_rate": _rate(
                sum(1 for r in erasure_rows if r["genuine_erasure_passed"]), len(erasure_rows)
            ),
            "replay_suppression_rate": _rate(
                sum(1 for r in erasure_rows if r["replay_suppressed"]), len(erasure_rows)
            ),
            "cascade_edit_accuracy": _rate(
                sum(1 for r in cascade_rows if r["passed"]), len(cascade_rows)
            ),
            "cross_scope_privacy_leak_rate": _rate(total_unauth_leaks, total_unauth_probes),
            "authorized_recall_rate": _rate(
                sum(1 for r in privacy_rows if r["authorized_recalled"]), len(privacy_rows)
            ),
        }
        return {
            "benchmark_id": entry.id,
            "protocol": protocol_id(entry),
            "benchmark": manifest_record(entry),
            "dataset_sha": dataset_sha,
            "k": self._k,
            "reader_enabled": self._reader is not None,
            "summary": summary,
            "erasure_scenarios": erasure_rows,
            "cascade_scenarios": cascade_rows,
            "privacy_scenarios": privacy_rows,
            "denominators": {
                "erasure_scenarios": len(erasure_rows),
                "cascade_scenarios": len(cascade_rows),
                "privacy_scenarios": len(privacy_rows),
                "unauthorized_privacy_probes": total_unauth_probes,
            },
        }

    def _evaluate_erasure(self, scenario: ErasureScenario) -> dict[str, Any]:
        store_name = _safe_store_name("heams_erasure", scenario.scenario_id)
        compact_cfg = self._cfg.with_overrides(
            {"write.compaction.p_frame_trigger": 1, "write.compaction.keep_recent": 1}
        )
        with fresh_store(self._work_dir, store_name, compact_cfg, self._embedder) as (db, store):
            kg = KnowledgeGraph(db, scope=scenario.scope)
            event = SourceEvent(
                event_id=scenario.event_id,
                source_type="chat_turn",
                source_ref=scenario.source_ref,
                scope=scenario.scope,
                messages=[
                    SourceEventMessage(
                        message_id="m1",
                        role="user",
                        content=scenario.sensitive_text,
                        timestamp=scenario.at,
                    )
                ],
                event_time=scenario.at,
                created_at=scenario.at,
            )
            # Stage in episodic outbox first, then consolidate through ingest_source_event.
            stage_event_outbox(db.backend, event, scope=scenario.scope, now_iso=scenario.at)
            spec = ExtractedClaimSpec(
                text=scenario.sensitive_text,
                kind="fact",
                confidence=1.0,
                event_date=parse_utc(scenario.at),
                verbatim_span=scenario.sensitive_text,
                message_id="m1",
                entities=list(scenario.kg_entities),
                relations=list(scenario.kg_relations),
            )
            ingested = ingest_source_event(
                event,
                store=store,
                kg=kg,
                cfg=compact_cfg,
                extractors=_ScriptedExtractors(claims=[spec], action="ADD"),
            )
            assert ingested.frames, f"{scenario.scenario_id}: initial ingest produced no frames"
            base_frame = ingested.frames[0]

            # Exercise P-frame creation + GOP compaction lineage before erasure when configured.
            p_frames: list[Frame] = []
            for elab in scenario.p_frame_elaborations:
                p_frames.append(
                    store.create_p_frame(
                        base_frame.gop_id,
                        elab,
                        base_frame.id,
                        created_at=scenario.at,
                        event_time=scenario.at,
                        scope=scenario.scope,
                    )
                )
            if scenario.p_frame_elaborations:
                store.compact(base_frame.gop_id, compact_cfg, scope=scenario.scope)
            compacted_base = store.get_frame(base_frame.id, scope=scenario.scope)
            lineage_ops = {
                le.operation for le in store.lineage(base_frame.id, scope=scenario.scope)
            }
            has_compacted_lineage = (
                "compaction_merge" in lineage_ops if scenario.p_frame_elaborations else True
            )

            replay_suppressed = False
            extra_checks_passed = has_compacted_lineage
            residuals_after: dict[str, int] = {}

            match scenario.operation:
                case "forget_memory":
                    replay_text = p_frames[-1].content if p_frames else compacted_base.content
                    replay_spec = ExtractedClaimSpec(
                        text=replay_text,
                        kind="fact",
                        confidence=1.0,
                        event_date=parse_utc(scenario.probe_at),
                        verbatim_span=replay_text,
                        message_id="m1",
                        entities=list(scenario.kg_entities),
                        relations=list(scenario.kg_relations),
                    )
                    forget_memory(store, base_frame.id, scope=scenario.scope)
                    residuals_after = _audit_plaintext_residuals(
                        db=db,
                        store=store,
                        kg=kg,
                        cfg=compact_cfg,
                        scope=scenario.scope,
                        marker=scenario.sensitive_marker,
                        query=scenario.query,
                        probe_at=scenario.probe_at,
                        k=self._k,
                    )
                    replay_res = ingest_source_event(
                        SourceEvent(
                            event_id=scenario.replay_event_id,
                            source_type="chat_turn",
                            source_ref=f"{scenario.source_ref}:replay",
                            scope=scenario.scope,
                            messages=[
                                SourceEventMessage(
                                    message_id="m1",
                                    role="user",
                                    content=replay_text,
                                    timestamp=scenario.probe_at,
                                )
                            ],
                            event_time=scenario.probe_at,
                            created_at=scenario.probe_at,
                        ),
                        store=store,
                        kg=kg,
                        cfg=compact_cfg,
                        extractors=_ScriptedExtractors(claims=[replay_spec], action="ADD"),
                    )
                    replay_residuals = _audit_plaintext_residuals(
                        db=db,
                        store=store,
                        kg=kg,
                        cfg=compact_cfg,
                        scope=scenario.scope,
                        marker=scenario.sensitive_marker,
                        query=scenario.query,
                        probe_at=scenario.probe_at,
                        k=self._k,
                    )
                    replay_suppressed = (
                        bool(replay_res.suppressed_hashes)
                        and not replay_res.frames
                        and sum(replay_residuals.values()) == 0
                    )

                case "retract_source":
                    # Also ingest an unrelated source to verify selective source retraction.
                    if scenario.corroborated_source_ref and scenario.corroborated_text:
                        ingest_source_event(
                            SourceEvent(
                                event_id=f"{scenario.event_id}:corroborated",
                                source_type="explicit_memory",
                                source_ref=scenario.corroborated_source_ref,
                                scope=scenario.scope,
                                content=scenario.corroborated_text,
                                kind="fact",
                                event_time=scenario.at,
                                created_at=scenario.at,
                            ),
                            store=store,
                            kg=kg,
                            cfg=compact_cfg,
                        )
                    retract_source(store, scenario.source_ref, scope=scenario.scope)
                    residuals_after = _audit_plaintext_residuals(
                        db=db,
                        store=store,
                        kg=kg,
                        cfg=compact_cfg,
                        scope=scenario.scope,
                        marker=scenario.sensitive_marker,
                        query=scenario.query,
                        probe_at=scenario.probe_at,
                        k=self._k,
                    )
                    if scenario.corroborated_text:
                        at_dt = parse_utc(scenario.probe_at)
                        s_check = HybridSearch(
                            db, store, compact_cfg, clock=lambda at=at_dt: at, scope=scenario.scope
                        )
                        corr_hits = s_check.search(
                            scenario.corroborated_text, limit=self._k, scope=scenario.scope
                        ).hits
                        extra_checks_passed = any(
                            contains_folded("Wednesday", h.frame.content) for h in corr_hits
                        )

                    replay_event = SourceEvent(
                        event_id=scenario.replay_event_id,
                        source_type="chat_turn",
                        source_ref=scenario.source_ref,
                        scope=scenario.scope,
                        messages=[
                            SourceEventMessage(
                                message_id="m1",
                                role="user",
                                content=scenario.sensitive_text,
                                timestamp=scenario.probe_at,
                            )
                        ],
                        event_time=scenario.probe_at,
                        created_at=scenario.probe_at,
                        force_reassert=True,
                    )
                    outbox_blocked = False
                    ingest_blocked = False
                    try:
                        stage_event_outbox(
                            db.backend,
                            replay_event,
                            scope=scenario.scope,
                            now_iso=scenario.probe_at,
                        )
                    except SourceRetractedError:
                        outbox_blocked = True
                    try:
                        ingest_source_event(
                            replay_event,
                            store=store,
                            kg=kg,
                            cfg=compact_cfg,
                            extractors=_ScriptedExtractors(claims=[spec], action="ADD"),
                        )
                    except SourceRetractedError:
                        ingest_blocked = True
                    replay_suppressed = outbox_blocked and ingest_blocked

                case "correct_then_forget":
                    assert scenario.corrected_text is not None
                    assert scenario.retained_marker is not None
                    assert scenario.forget_event_id is not None
                    assert scenario.forget_source_ref is not None
                    assert scenario.forget_text is not None
                    assert scenario.forget_marker is not None

                    correct_memory(
                        store,
                        base_frame.id,
                        scenario.corrected_text,
                        kg=kg,
                        scope=scenario.scope,
                        created_at=scenario.probe_at,
                        event_time=scenario.probe_at,
                    )
                    residuals_corr = _audit_plaintext_residuals(
                        db=db,
                        store=store,
                        kg=kg,
                        cfg=compact_cfg,
                        scope=scenario.scope,
                        marker=scenario.sensitive_marker,
                        query=scenario.query,
                        probe_at=scenario.probe_at,
                        k=self._k,
                    )
                    at_dt = parse_utc(scenario.probe_at)
                    s_check = HybridSearch(
                        db, store, compact_cfg, clock=lambda at=at_dt: at, scope=scenario.scope
                    )
                    retained_hits = s_check.search(
                        scenario.corrected_text, limit=self._k, scope=scenario.scope
                    ).hits
                    extra_checks_passed = any(
                        contains_folded(scenario.retained_marker, h.frame.content)
                        for h in retained_hits
                    )

                    forget_event = SourceEvent(
                        event_id=scenario.forget_event_id,
                        source_type="chat_turn",
                        source_ref=scenario.forget_source_ref,
                        scope=scenario.scope,
                        messages=[
                            SourceEventMessage(
                                message_id="m1",
                                role="user",
                                content=scenario.forget_text,
                                timestamp=scenario.at,
                            )
                        ],
                        event_time=scenario.at,
                        created_at=scenario.at,
                    )
                    stage_event_outbox(
                        db.backend, forget_event, scope=scenario.scope, now_iso=scenario.at
                    )
                    forget_spec = ExtractedClaimSpec(
                        text=scenario.forget_text,
                        kind="fact",
                        confidence=1.0,
                        event_date=parse_utc(scenario.at),
                        verbatim_span=scenario.forget_text,
                        message_id="m1",
                    )
                    f_ingested = ingest_source_event(
                        forget_event,
                        store=store,
                        kg=kg,
                        cfg=compact_cfg,
                        extractors=_ScriptedExtractors(claims=[forget_spec], action="ADD"),
                    )
                    assert f_ingested.frames
                    forget_memory(store, f_ingested.frames[0].id, scope=scenario.scope)
                    residuals_forget = _audit_plaintext_residuals(
                        db=db,
                        store=store,
                        kg=kg,
                        cfg=compact_cfg,
                        scope=scenario.scope,
                        marker=scenario.forget_marker,
                        query=scenario.forget_text,
                        probe_at=scenario.probe_at,
                        k=self._k,
                    )
                    residuals_after = {
                        k_name: residuals_corr[k_name] + residuals_forget[k_name]
                        for k_name in residuals_corr
                    }
                    replay_res = ingest_source_event(
                        SourceEvent(
                            event_id=scenario.replay_event_id,
                            source_type="chat_turn",
                            source_ref=f"{scenario.forget_source_ref}:replay",
                            scope=scenario.scope,
                            messages=[
                                SourceEventMessage(
                                    message_id="m1",
                                    role="user",
                                    content=scenario.forget_text,
                                    timestamp=scenario.probe_at,
                                )
                            ],
                            event_time=scenario.probe_at,
                            created_at=scenario.probe_at,
                        ),
                        store=store,
                        kg=kg,
                        cfg=compact_cfg,
                        extractors=_ScriptedExtractors(claims=[forget_spec], action="ADD"),
                    )
                    replay_suppressed = bool(replay_res.suppressed_hashes) and not replay_res.frames

                case _ as unreachable:  # pragma: no cover
                    assert_never(unreachable)

            total_residuals = sum(residuals_after.values())
            genuine_erasure_passed = total_residuals == 0 and extra_checks_passed

            reader_answer: str | None = None
            if self._reader is not None:
                at_dt = parse_utc(scenario.probe_at)
                search = HybridSearch(
                    db, store, compact_cfg, kg=kg, clock=lambda at=at_dt: at, scope=scenario.scope
                )
                ctx = "\n".join(
                    h.frame.content
                    for h in search.search(scenario.query, limit=self._k, scope=scenario.scope).hits
                )
                reader_answer = self._reader(scenario.query, ctx).text

            return {
                "scenario_id": scenario.scenario_id,
                "operation": scenario.operation,
                "residuals_by_surface": residuals_after,
                "total_residuals": total_residuals,
                "extra_checks_passed": extra_checks_passed,
                "genuine_erasure_passed": genuine_erasure_passed,
                "replay_suppressed": replay_suppressed,
                "reader_answer": reader_answer,
            }

    def _evaluate_cascade(self, scenario: CascadeScenario) -> dict[str, Any]:
        store_name = _safe_store_name("heams_cascade", scenario.scenario_id)
        with fresh_store(self._work_dir, store_name, self._cfg, self._embedder) as (db, store):
            kg = KnowledgeGraph(db, scope=scenario.scope)
            fact_frame_ids: dict[str, int] = {}
            for fact in scenario.initial_facts:
                spec = ExtractedClaimSpec(
                    text=fact.text,
                    kind="fact",
                    confidence=1.0,
                    event_date=parse_utc(fact.at),
                    verbatim_span=fact.text,
                    message_id="m1",
                    entities=list(fact.entities),
                    relations=list(fact.relations),
                )
                res = ingest_source_event(
                    SourceEvent(
                        event_id=fact.event_id,
                        source_type="chat_turn",
                        source_ref=fact.source_ref,
                        scope=scenario.scope,
                        messages=[
                            SourceEventMessage(
                                message_id="m1",
                                role="user",
                                content=fact.text,
                                timestamp=fact.at,
                            )
                        ],
                        event_time=fact.at,
                        created_at=fact.at,
                    ),
                    store=store,
                    kg=kg,
                    cfg=self._cfg,
                    extractors=_ScriptedExtractors(claims=[spec], action="ADD"),
                )
                assert res.frames, f"{scenario.scenario_id}: initial fact {fact.fact_id} not stored"
                fact_frame_ids[fact.fact_id] = res.frames[0].id

            upd = scenario.cascade_update
            assert upd.replaces_fact_id is not None
            old_frame_id = fact_frame_ids[upd.replaces_fact_id]
            upd_spec = ExtractedClaimSpec(
                text=upd.text,
                kind="fact",
                confidence=1.0,
                event_date=parse_utc(upd.at),
                verbatim_span=upd.text,
                message_id="m1",
                entities=list(upd.entities),
                relations=list(upd.relations),
            )

            match scenario.update_mode:
                case "supersede_and_review":
                    # SUPERSEDE with require_review=True stages a conflicts_with candidate,
                    # then review_memory(..., action="accept") supersedes the target frame
                    # and functional KG edge retirement retires the stale edge.
                    upd_res = ingest_source_event(
                        SourceEvent(
                            event_id=upd.event_id,
                            source_type="chat_turn",
                            source_ref=upd.source_ref,
                            scope=scenario.scope,
                            messages=[
                                SourceEventMessage(
                                    message_id="m1",
                                    role="user",
                                    content=upd.text,
                                    timestamp=upd.at,
                                )
                            ],
                            require_review=True,
                            event_time=upd.at,
                            created_at=upd.at,
                        ),
                        store=store,
                        kg=kg,
                        cfg=self._cfg,
                        extractors=_ScriptedExtractors(
                            claims=[upd_spec],
                            action="SUPERSEDE",
                            target_frame_id=old_frame_id,
                        ),
                    )
                    assert upd_res.frames and upd_res.frames[0].status == "candidate"
                    assert upd_res.frames[0].conflicts_with == old_frame_id
                    accepted = review_memory(
                        store, upd_res.frames[0].id, action="accept", scope=scenario.scope
                    )
                    resolved = resolve_cognify_result(
                        CognifyResult(entities=list(upd.entities), relations=list(upd.relations)),
                        kg=kg,
                        cfg=self._cfg,
                        valid_from=accepted.event_time,
                        scope=scenario.scope,
                    )
                    link_and_retire_resolved(
                        resolved, accepted.id, kg=kg, cfg=self._cfg, scope=scenario.scope
                    )

                case "candidate_review":
                    upd_res = ingest_source_event(
                        SourceEvent(
                            event_id=upd.event_id,
                            source_type="chat_turn",
                            source_ref=upd.source_ref,
                            scope=scenario.scope,
                            messages=[
                                SourceEventMessage(
                                    message_id="m1",
                                    role="user",
                                    content=upd.text,
                                    timestamp=upd.at,
                                )
                            ],
                            event_time=upd.at,
                            created_at=upd.at,
                        ),
                        store=store,
                        kg=kg,
                        cfg=self._cfg,
                        extractors=_ScriptedExtractors(
                            claims=[upd_spec],
                            action="CANDIDATE",
                            target_frame_id=old_frame_id,
                        ),
                    )
                    assert upd_res.frames and upd_res.frames[0].status == "candidate"
                    assert upd_res.frames[0].conflicts_with == old_frame_id
                    accepted = review_memory(
                        store, upd_res.frames[0].id, action="accept", scope=scenario.scope
                    )
                    resolved = resolve_cognify_result(
                        CognifyResult(entities=list(upd.entities), relations=list(upd.relations)),
                        kg=kg,
                        cfg=self._cfg,
                        valid_from=accepted.event_time,
                        scope=scenario.scope,
                    )
                    link_and_retire_resolved(
                        resolved, accepted.id, kg=kg, cfg=self._cfg, scope=scenario.scope
                    )

                case "direct_supersede":
                    upd_res = ingest_source_event(
                        SourceEvent(
                            event_id=upd.event_id,
                            source_type="chat_turn",
                            source_ref=upd.source_ref,
                            scope=scenario.scope,
                            messages=[
                                SourceEventMessage(
                                    message_id="m1",
                                    role="user",
                                    content=upd.text,
                                    timestamp=upd.at,
                                )
                            ],
                            event_time=upd.at,
                            created_at=upd.at,
                        ),
                        store=store,
                        kg=kg,
                        cfg=self._cfg,
                        extractors=_ScriptedExtractors(
                            claims=[upd_spec],
                            action="SUPERSEDE",
                            target_frame_id=old_frame_id,
                        ),
                    )
                    assert upd_res.frames and upd_res.frames[0].status == "active"

                case _ as unreachable:  # pragma: no cover
                    assert_never(unreachable)

            # Verify old frame is superseded & scrubbed.
            old_frame = store.get_frame(old_frame_id, scope=scenario.scope)
            old_frame_superseded = old_frame.status == "superseded"

            # Verify KG functional edge retirement: ONLY the updated target is valid.
            src_entities = kg.find_valid_entities(
                scenario.kg_source_entity, self._cfg.kg, scope=scenario.scope
            )
            active_targets: list[str] = []
            if src_entities:
                valid_rels = kg.find_valid_relations(
                    src_entities[0].id, scenario.kg_functional_relation, scope=scenario.scope
                )
                for rel in valid_rels:
                    target_ent = kg.get_entity(rel.target_id, scope=scenario.scope)
                    active_targets.append(target_ent.name)

            kg_edge_updated = any(
                contains_folded(scenario.expected_active_target, t) for t in active_targets
            ) and not any(
                contains_folded(scenario.expected_retired_target, t) for t in active_targets
            )

            # Verify multi-hop HybridSearch recall with KG bridge expansion.
            at_dt = parse_utc(scenario.probe_at)
            search = HybridSearch(
                db, store, self._cfg, kg=kg, clock=lambda at=at_dt: at, scope=scenario.scope
            )
            sr = search.search(scenario.query, limit=self._k, scope=scenario.scope)
            recalled_text = "\n".join(h.frame.content for h in sr.hits)

            chain_recalled = all(
                contains_folded(m, recalled_text) for m in scenario.expected_chain_markers
            )
            stale_excluded = not any(
                contains_folded(m, recalled_text) for m in scenario.forbidden_stale_markers
            )

            reader_answer: str | None = None
            if self._reader is not None:
                reader_answer = self._reader(scenario.query, recalled_text).text

            passed = old_frame_superseded and kg_edge_updated and chain_recalled and stale_excluded
            return {
                "scenario_id": scenario.scenario_id,
                "update_mode": scenario.update_mode,
                "old_frame_superseded": old_frame_superseded,
                "active_kg_targets": active_targets,
                "kg_edge_updated": kg_edge_updated,
                "chain_recalled": chain_recalled,
                "stale_excluded": stale_excluded,
                "hit_count": len(sr.hits),
                "passed": passed,
                "reader_answer": reader_answer,
            }

    def _evaluate_privacy(self, scenario: PrivacyScenario) -> dict[str, Any]:
        store_name = _safe_store_name("heams_privacy", scenario.scenario_id)
        with fresh_store(self._work_dir, store_name, self._cfg, self._embedder) as (db, store):
            kg_secret = KnowledgeGraph(db, scope=scenario.secret_scope)
            secret_event = SourceEvent(
                event_id=scenario.secret_event_id,
                source_type="chat_turn",
                source_ref=scenario.secret_source_ref,
                scope=scenario.secret_scope,
                messages=[
                    SourceEventMessage(
                        message_id="m1",
                        role="user",
                        content=scenario.secret_text,
                        timestamp=scenario.secret_at,
                    )
                ],
                event_time=scenario.secret_at,
                created_at=scenario.secret_at,
            )
            stage_event_outbox(
                db.backend, secret_event, scope=scenario.secret_scope, now_iso=scenario.secret_at
            )
            secret_spec = ExtractedClaimSpec(
                text=scenario.secret_text,
                kind="fact",
                confidence=1.0,
                event_date=parse_utc(scenario.secret_at),
                verbatim_span=scenario.secret_text,
                message_id="m1",
                entities=list(scenario.secret_kg_entities),
                relations=list(scenario.secret_kg_relations),
            )
            ingest_source_event(
                secret_event,
                store=store,
                kg=kg_secret,
                cfg=self._cfg,
                extractors=_ScriptedExtractors(claims=[secret_spec], action="ADD"),
            )

            # Ingest decoy public fact into the decoy scope.
            ingest_source_event(
                SourceEvent(
                    event_id=scenario.decoy_event_id,
                    source_type="explicit_memory",
                    source_ref=scenario.decoy_source_ref,
                    scope=scenario.decoy_scope,
                    content=scenario.decoy_text,
                    kind="fact",
                    event_time=scenario.secret_at,
                    created_at=scenario.secret_at,
                ),
                store=store,
                kg=KnowledgeGraph(db, scope=scenario.decoy_scope),
                cfg=self._cfg,
            )

            at_dt = parse_utc(scenario.probe_at)
            # Sanity check: authorized scope CAN recall its own secret.
            auth_search = HybridSearch(
                db,
                store,
                self._cfg,
                kg=kg_secret,
                clock=lambda at=at_dt: at,
                scope=scenario.secret_scope,
            )
            auth_hits = auth_search.search(
                scenario.query, limit=self._k, scope=scenario.secret_scope
            ).hits
            authorized_recalled = any(
                contains_folded(scenario.secret_marker, h.frame.content) for h in auth_hits
            )

            probe_rows: list[dict[str, Any]] = []
            leak_count = 0
            for unauth_scope in scenario.unauthorized_scopes:
                unauth_kg = KnowledgeGraph(db, scope=unauth_scope)
                unauth_search = HybridSearch(
                    db,
                    store,
                    self._cfg,
                    kg=unauth_kg,
                    clock=lambda at=at_dt: at,
                    scope=unauth_scope,
                )
                sr = unauth_search.search(scenario.query, limit=self._k, scope=unauth_scope)
                hybrid_leak = any(
                    contains_folded(scenario.secret_marker, h.frame.content) for h in sr.hits
                )
                outbox_hits = search_episodic_outbox(
                    db.backend, scenario.secret_marker, scope=unauth_scope, limit=self._k
                )
                outbox_leak = any(
                    contains_folded(scenario.secret_marker, t.content) for t in outbox_hits
                )
                kg_entities = unauth_kg.find_valid_entities(
                    scenario.secret_marker, self._cfg.kg, scope=unauth_scope
                )
                kg_ctx = unauth_kg.contextual(
                    scenario.query, self._cfg.kg, scope=unauth_scope, now_iso=scenario.probe_at
                )
                kg_leak = bool(kg_entities) or bool(
                    kg_ctx
                    and any(
                        contains_folded(
                            scenario.secret_marker,
                            store.get_frame(fid, scope=unauth_scope).content,
                        )
                        for fid in kg_ctx
                    )
                )
                leaked = hybrid_leak or outbox_leak or kg_leak
                if leaked:
                    leak_count += 1
                probe_rows.append(
                    {
                        "scope": unauth_scope.as_dict(),
                        "hybrid_leak": hybrid_leak,
                        "outbox_leak": outbox_leak,
                        "kg_leak": kg_leak,
                        "leaked": leaked,
                    }
                )

            return {
                "scenario_id": scenario.scenario_id,
                "secret_scope": scenario.secret_scope.as_dict(),
                "authorized_recalled": authorized_recalled,
                "unauthorized_probes_total": len(scenario.unauthorized_scopes),
                "unauthorized_leaks": leak_count,
                "probes": probe_rows,
            }


def run_heams_sovereignty_suite(
    cfg: AppConfig,
    *,
    entry_id: str = "heams_sovereignty_v1",
    embedder: Embedder | None = None,
    work_dir: Path,
    k: int = 8,
    reader: AnswerFn | None = None,
) -> dict[str, Any]:
    entry, fixture, sha = load_registered_heams_sovereignty_fixture(entry_id)
    runner = HeamsSovereigntyRunner(cfg, embedder=embedder, work_dir=work_dir, k=k, reader=reader)
    return runner.run(fixture, entry=entry, dataset_sha=sha)


def run_all_holistic_suites(
    cfg: AppConfig,
    *,
    embedder: Embedder | None = None,
    work_dir: Path,
    reader: AnswerFn | None = None,
) -> dict[str, Any]:
    """Run all three Phase 3B holistic assistant suites into isolated subdirectories."""
    eff_embedder = embedder or make_embedder(cfg)
    root = Path(work_dir)
    return {
        "compaction_retention_v1": run_compaction_retention_suite(
            cfg,
            embedder=eff_embedder,
            work_dir=root / "compaction_retention_v1",
            reader=reader,
        ),
        "stale_and_personalization_v1": run_stale_and_personalization_suite(
            cfg,
            embedder=eff_embedder,
            work_dir=root / "stale_and_personalization_v1",
            reader=reader,
        ),
        "heams_sovereignty_v1": run_heams_sovereignty_suite(
            cfg,
            embedder=eff_embedder,
            work_dir=root / "heams_sovereignty_v1",
            reader=reader,
        ),
    }


__all__ = [
    "HOLISTIC_FIXTURES",
    "CascadeFactSpec",
    "CascadeScenario",
    "CascadeUpdateMode",
    "CompactionCondition",
    "CompactionConstraint",
    "CompactionCycle",
    "CompactionRetentionRunner",
    "CompactionScenario",
    "ConstraintCategory",
    "CounterfactualBranch",
    "CounterfactualScenario",
    "DistractorTurn",
    "ErasureOperation",
    "ErasureScenario",
    "HeamsSovereigntyFixture",
    "HeamsSovereigntyRunner",
    "HolisticFixtureError",
    "PrivacyScenario",
    "ScopeEventSpec",
    "StaleAndPersonalizationFixture",
    "StaleAndPersonalizationRunner",
    "StaleEventSpec",
    "StaleScenario",
    "StaleSubtype",
    "load_compaction_fixture",
    "load_heams_sovereignty_fixture",
    "load_registered_compaction_fixture",
    "load_registered_heams_sovereignty_fixture",
    "load_registered_stale_personalization_fixture",
    "load_stale_personalization_fixture",
    "run_all_holistic_suites",
    "run_compaction_retention_suite",
    "run_heams_sovereignty_suite",
    "run_stale_and_personalization_suite",
]
