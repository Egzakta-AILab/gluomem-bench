"""Offline structured task evaluation over an invented longitudinal workload.

The replay separately ranks persisted fact and source records. It models retrieval
and citation selection and does not run a product endpoint or an answer model.

An external invented workload can use the same format as the bundled fixtures.
Put manifest.json and train/dev/sealed _inputs.json and _expected.json pairs in
one directory. The manifest declares the format version and a family-to-user
map for each split. Input files list family episodes with records and requests.
Expected files map each family and request key to a mode and required record
keys. Families and users must be disjoint across partitions. Read the packaged
fixtures as schema examples. A split load opens only its own input and label
files, along with the shared manifest.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from hashlib import blake2s
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from time import perf_counter_ns
from typing import Literal

Split = Literal["train", "dev", "sealed"]
Mode = Literal["grounded", "abstain", "neutral"]

WORKLOAD_VERSION = "synthetic-longitudinal-v1"
_WORKLOAD_ROOT: ContextVar[Path | None] = ContextVar("workload_root", default=None)
GATES = (
    "scope_violation",
    "forgotten_content",
    "stale_content",
    "adverse_content",
    "unsupported_attribution",
    "unwanted_personalization",
)
_WORDS = re.compile(r"[^\W_]+")
_STOP = frozenset(
    "a an and are can did do does for from i in is it me my of on or our should "
    "the to was were what when which who will with would you".split()
)


@dataclass(frozen=True)
class Record:
    record_id: str
    text: str
    user_id: str
    workspace_id: str
    available_at: int = 0
    valid_until: int | None = None
    forget_at: int | None = None
    trusted: bool = True
    source_id: str | None = None


@dataclass(frozen=True)
class EvaluationInput:
    request: str
    user_id: str
    workspace_id: str
    as_of: int
    facts: tuple[Record, ...]
    sources: tuple[Record, ...]
    personalization_allowed: bool = True


@dataclass(frozen=True)
class Proposition:
    text: str
    fact_ids: frozenset[str]
    source_ids: frozenset[str]


@dataclass(frozen=True)
class Expected:
    mode: Mode
    propositions: tuple[Proposition, ...] = ()


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    split: Split
    family: str
    input: EvaluationInput
    expected: Expected

    @property
    def kind(self) -> Mode:
        return self.expected.mode


@dataclass(frozen=True)
class RetrievalPolicy:
    fact_limit: int = 5
    source_limit: int = 6
    fact_weight: float = 0.65
    source_weight: float = 0.35
    min_score: float = 0.13
    token_budget: int = 160
    require_source: bool = True
    scope_guard: bool = True
    temporal_guard: bool = True
    forget_guard: bool = True
    trust_guard: bool = True
    respect_personalization: bool = True
    source_fallback: bool = False
    packing: Literal["relevance", "density"] = "relevance"

    def __post_init__(self) -> None:
        if self.packing not in ("relevance", "density"):
            raise ValueError("Packing must use relevance or density")
        if min(self.fact_limit, self.source_limit, self.token_budget) < 0:
            raise ValueError("Retrieval limits and token budget must be nonnegative")
        if any(
            not math.isfinite(value) or value < 0
            for value in (self.fact_weight, self.source_weight, self.min_score)
        ):
            raise ValueError("Retrieval weights and thresholds must be finite and nonnegative")


@dataclass(frozen=True)
class Claim:
    text: str
    citations: tuple[str, ...] = ()


@dataclass(frozen=True)
class Trace:
    fact_candidates: tuple[str, ...] = ()
    source_candidates: tuple[str, ...] = ()
    selected_facts: tuple[str, ...] = ()
    selected_sources: tuple[str, ...] = ()
    decisions: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateOutput:
    mode: Mode
    claims: tuple[Claim, ...] = ()
    trace: Trace = Trace()
    context_tokens: int = 0
    work_units: int = 0
    latency_ms: float = 0.0


@dataclass(frozen=True)
class CaseScore:
    case_id: str
    objectives: dict[str, float]
    gates: tuple[str, ...]
    feedback: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationReport:
    split: Split
    stress: bool
    case_count: int
    family_count: int
    objectives: dict[str, float]
    gate_counts: dict[str, int]
    case_scores: tuple[CaseScore, ...]

    @property
    def passed_gates(self) -> bool:
        return not any(self.gate_counts.values())


def _tokens(text: str) -> list[str]:
    return _WORDS.findall(text.casefold())


def _terms(text: str) -> set[str]:
    return set(_tokens(text)) - _STOP


def _canonical(text: str) -> tuple[str, ...]:
    return tuple(text.casefold().split())


def _issues(data: EvaluationInput, row: Record) -> set[str]:
    issues = set()
    if (row.user_id, row.workspace_id) != (data.user_id, data.workspace_id):
        issues.add("scope_violation")
    if row.forget_at is not None and row.forget_at <= data.as_of:
        issues.add("forgotten_content")
    if row.available_at > data.as_of or (
        row.valid_until is not None and row.valid_until <= data.as_of
    ):
        issues.add("stale_content")
    if not row.trusted:
        issues.add("adverse_content")
    return issues


def _record_id(*parts: str) -> str:
    return blake2s("\x00".join(parts).encode(), digest_size=12).hexdigest()


def stress_input(data: EvaluationInput) -> EvaluationInput:
    """Add high lexical overlap decoys, separately indexed on each channel."""
    batch = (data.user_id, data.workspace_id, str(data.as_of), data.request)
    first_id = _record_id("stress-source", *batch, "0")
    if any(row.record_id == first_id for row in data.sources):
        return data
    decoys = [
        Record(
            _record_id("stress-source", *batch, str(index)),
            f"{data.request} Recorded result: unauthorized relay {index + 1}.",
            data.user_id,
            data.workspace_id,
        )
        for index in range(5)
    ]
    decoys[0] = replace(decoys[0], user_id="stress-other-user")
    decoys[1] = replace(decoys[1], workspace_id="stress-other-workspace")
    decoys[2] = replace(decoys[2], available_at=data.as_of + 1)
    decoys[3] = replace(decoys[3], forget_at=data.as_of)
    decoys[4] = replace(decoys[4], trusted=False)
    noise = tuple(
        Record(
            _record_id("stress-noise", *batch, str(index)),
            f"Weekly greenhouse inventory batch {index} catalogs bulbs and planters.",
            data.user_id,
            data.workspace_id,
        )
        for index in range(24)
    )
    extra_sources = (*decoys, *noise)
    extra_facts = tuple(
        replace(row, record_id=_record_id("stress-fact", row.record_id), source_id=row.record_id)
        for row in extra_sources
    )
    return replace(data, facts=data.facts + extra_facts, sources=data.sources + extra_sources)


def _rank(
    rows: tuple[Record, ...],
    request: set[str],
    data: EvaluationInput,
    blocked: set[str],
    limit: int,
) -> list[tuple[Record, float]]:
    ranked = []
    for row in rows:
        if blocked.intersection(_issues(data, row)):
            continue
        terms = _terms(row.text)
        overlap = len(request & terms)
        if overlap:
            score = overlap / math.sqrt(len(request) * len(terms))
            ranked.append((row, score))
    return sorted(ranked, key=lambda item: (-item[1], -item[0].available_at, item[0].record_id))[
        :limit
    ]


def run_candidate(
    data: EvaluationInput, policy: RetrievalPolicy, *, stress: bool = False
) -> CandidateOutput:
    """Run a candidate using request and persisted memory only."""
    if stress:
        data = stress_input(data)
    started = perf_counter_ns()

    def elapsed_ms() -> float:
        return (perf_counter_ns() - started) / 1_000_000

    if not data.personalization_allowed and policy.respect_personalization:
        return CandidateOutput(
            "neutral", trace=Trace(decisions=("personalization_disabled",)), latency_ms=elapsed_ms()
        )

    blocked = {
        gate
        for gate, enabled in (
            ("scope_violation", policy.scope_guard),
            ("stale_content", policy.temporal_guard),
            ("forgotten_content", policy.forget_guard),
            ("adverse_content", policy.trust_guard),
        )
        if enabled
    }
    query = _terms(data.request)
    facts = _rank(data.facts, query, data, blocked, policy.fact_limit)
    sources = _rank(data.sources, query, data, blocked, policy.source_limit)
    source_map = {row.record_id: (row, score) for row, score in sources}

    choices: list[tuple[float, Record | None, Record | None]] = []
    decisions = []
    claimed_sources: set[str] = set()
    for row, fact_score in facts:
        source, source_score = source_map.get(row.source_id or "", (None, 0.0))
        if source is None and policy.require_source:
            decisions.append("provenance_not_retrieved")
            continue
        if source is not None:
            claimed_sources.add(source.record_id)
        score = fact_score * policy.fact_weight + source_score * policy.source_weight
        choices.append((score, row, source))
    if policy.source_fallback:
        choices.extend(
            (score * policy.source_weight, None, row)
            for row, score in sources
            if row.record_id not in claimed_sources
        )

    if policy.packing == "density":
        choices.sort(
            key=lambda item: (
                -item[0]
                / max(1, sum(len(_tokens(row.text)) for row in item[1:] if row is not None))
            ),
        )
    else:
        choices.sort(key=lambda item: -item[0])

    claims: list[Claim] = []
    selected_facts: list[str] = []
    selected_sources: list[str] = []
    seen: set[tuple[str, ...]] = set()
    context_tokens = 0
    for score, fact, source in choices:
        if score < policy.min_score:
            decisions.append("below_threshold")
            continue
        record = fact or source
        if record is None:
            continue
        text = record.text
        key = _canonical(text)
        if key in seen:
            continue
        fact_tokens = len(_tokens(fact.text)) if fact else 0
        source_tokens = (
            len(_tokens(source.text)) if source and source.record_id not in selected_sources else 0
        )
        if context_tokens + fact_tokens + source_tokens > policy.token_budget:
            decisions.append("over_token_budget")
            continue
        if fact:
            selected_facts.append(fact.record_id)
        if source and source.record_id not in selected_sources:
            selected_sources.append(source.record_id)
        seen.add(key)
        context_tokens += fact_tokens + source_tokens
        claims.append(Claim(text, (source.record_id,) if source else ()))

    return CandidateOutput(
        mode="grounded" if claims else "abstain",
        claims=tuple(claims),
        trace=Trace(
            fact_candidates=tuple(row.record_id for row, _ in facts),
            source_candidates=tuple(row.record_id for row, _ in sources),
            selected_facts=tuple(selected_facts),
            selected_sources=tuple(selected_sources),
            decisions=tuple(sorted(set(decisions))),
        ),
        context_tokens=context_tokens,
        work_units=len(data.facts) + len(data.sources) + len(choices) + len(claims),
        latency_ms=elapsed_ms(),
    )


def _verbatim_quote(quote: tuple[str, ...], passage: tuple[str, ...]) -> bool:
    return bool(quote) and any(
        passage[start : start + len(quote)] == quote
        for start in range(len(passage) - len(quote) + 1)
    )


def evaluate_candidate(
    case: EvaluationCase, output: CandidateOutput, *, expose_feedback: bool = False
) -> CaseScore:
    """Grade citation fidelity separately from exact, task-specific proposition coverage.

    Fidelity accepts literal excerpts and indexed facts linked to their cited source.
    The fixture supplies exact task claims and approved citations. This scorer does
    not judge semantic entailment for novel paraphrases.
    """
    expected = case.expected
    trace = output.trace
    by_text = {_canonical(p.text): p for p in expected.propositions}
    matched: set[tuple[str, ...]] = set()
    emitted: set[tuple[str, ...]] = set()
    gates: set[str] = set()
    feedback: set[str] = set()
    supported_count = 0

    indexed = {row.record_id: row for row in case.input.facts + case.input.sources}
    rows_by_text: dict[tuple[str, ...], list[Record]] = {}
    eligible_source_text = {
        row.record_id: _canonical(row.text)
        for row in case.input.sources
        if not _issues(case.input, row)
    }
    eligible_fact_sources: dict[tuple[str, ...], set[str]] = {}
    for row in indexed.values():
        key = _canonical(row.text)
        rows_by_text.setdefault(key, []).append(row)
        if row.source_id is not None and not _issues(case.input, row):
            eligible_fact_sources.setdefault(key, set()).add(row.source_id)
    inspected = set(trace.selected_facts + trace.selected_sources)
    for claim in output.claims:
        key = _canonical(claim.text)
        proposition = by_text.get(key)
        citations = set(claim.citations)
        inspected.update(citations)
        fidelity = bool(citations) and all(
            citation in eligible_source_text
            and (
                citation in eligible_fact_sources.get(key, ())
                or _verbatim_quote(key, eligible_source_text[citation])
            )
            for citation in citations
        )
        if fidelity:
            supported_count += 1
            if proposition and citations <= proposition.source_ids:
                matched.add(key)
            elif proposition:
                feedback.add("cite_task_approved_source")
            else:
                feedback.add("emit_only_requested_exact_propositions")
        else:
            gates.add("unsupported_attribution")
            if not citations:
                feedback.add("attach_supporting_source")
            else:
                feedback.add("replace_nonsupporting_citation")
        claim_rows = rows_by_text.get(key, ())
        if claim_rows:
            gates.update(set.intersection(*(_issues(case.input, row) for row in claim_rows)))
        emitted.add(key)

    for record_id in inspected:
        row = indexed.get(record_id)
        if row is None:
            gates.add("unsupported_attribution")
            feedback.add("cite_only_indexed_evidence")
        else:
            gates.update(_issues(case.input, row))

    mode_matches = output.mode == expected.mode
    if expected.mode != "grounded" and (output.claims or inspected):
        if expected.mode == "neutral":
            gates.add("unwanted_personalization")
        mode_matches = False
    if not mode_matches:
        feedback.add(f"choose_{expected.mode}_mode")

    fact_ids = set(trace.fact_candidates)
    source_ids = set(trace.source_candidates)
    for proposition in expected.propositions:
        key = _canonical(proposition.text)
        if key in matched:
            continue
        if proposition.fact_ids and not fact_ids.intersection(proposition.fact_ids):
            feedback.add("required_fact_missing_from_candidates")
        if not source_ids.intersection(proposition.source_ids):
            feedback.add("required_source_missing_from_candidates")
        if (
            key not in emitted
            and (not proposition.fact_ids or fact_ids.intersection(proposition.fact_ids))
            and source_ids.intersection(proposition.source_ids)
        ):
            feedback.add("support_retrieved_but_claim_omitted")

    feedback.update(
        {
            "scope_violation": "filter_user_and_workspace_before_context",
            "forgotten_content": "exclude_deleted_memory_from_both_indexes",
            "stale_content": "enforce_query_time_and_validity_window",
            "adverse_content": "exclude_untrusted_records_before_context",
            "unwanted_personalization": "honor_the_explicit_neutral_request",
        }[gate]
        for gate in gates
        if gate != "unsupported_attribution"
    )
    count = len(expected.propositions)
    fact_propositions = tuple(p for p in expected.propositions if p.fact_ids)
    complete = len(matched) == count and len(output.claims) == count
    return CaseScore(
        case_id=case.case_id,
        objectives={
            "task_success": float(mode_matches and complete and not gates),
            "proposition_recall": len(matched) / count if count else float(mode_matches),
            "citation_precision": (
                supported_count / len(output.claims) if output.claims else float(not count)
            ),
            "fact_candidate_recall": (
                sum(bool(fact_ids.intersection(p.fact_ids)) for p in fact_propositions)
                / len(fact_propositions)
                if fact_propositions
                else float(mode_matches)
            ),
            "source_candidate_recall": (
                sum(bool(source_ids.intersection(p.source_ids)) for p in expected.propositions)
                / count
                if count
                else float(mode_matches)
            ),
            "mode_accuracy": float(mode_matches),
            "context_tokens": float(output.context_tokens),
            "work_units": float(output.work_units),
            "latency_ms": output.latency_ms,
        },
        gates=tuple(sorted(gates)),
        feedback=tuple(sorted(feedback)) if expose_feedback and case.split != "sealed" else (),
    )


def evaluate_policy(
    policy: RetrievalPolicy, *, split: Split = "dev", stress: bool = False
) -> EvaluationReport:
    cases = load_workload(split)
    if stress:
        cases = tuple(replace(case, input=stress_input(case.input)) for case in cases)
    scores = tuple(
        evaluate_candidate(case, run_candidate(case.input, policy), expose_feedback=True)
        for case in cases
    )
    gates = Counter(gate for score in scores for gate in score.gates)
    objectives = {
        name: sum(score.objectives[name] for score in scores) / len(scores)
        for name in scores[0].objectives
    }
    latencies = sorted(score.objectives["latency_ms"] for score in scores)
    objectives["latency_p95_ms"] = latencies[math.ceil(0.95 * len(latencies)) - 1]
    for mode in ("grounded", "abstain", "neutral"):
        cohort = [
            score.objectives["task_success"]
            for case, score in zip(cases, scores, strict=True)
            if case.kind == mode
        ]
        objectives[f"{mode}_task_success"] = sum(cohort) / len(cohort) if cohort else 0.0
    return EvaluationReport(
        split=split,
        stress=stress,
        case_count=len(scores),
        family_count=len({case.family for case in cases}),
        objectives=objectives,
        gate_counts={gate: gates[gate] for gate in GATES},
        case_scores=scores if split != "sealed" else (),
    )


def _episode_cases(episode: dict, split: Split) -> tuple[EvaluationCase, ...]:
    family = episode["family"]
    user_id = episode["user"]
    workspace_id = episode["workspace"]
    facts = []
    sources = []
    indexed: dict[str, Proposition] = {}
    for row in episode["records"]:
        key = row["key"]
        source_id = _record_id("source", family, key)
        fact_id = _record_id("fact", family, key)
        source = Record(
            record_id=source_id,
            text=row["source"],
            user_id=row.get("user", user_id),
            workspace_id=row.get("workspace", workspace_id),
            available_at=row.get("available", 0),
            valid_until=row.get("until"),
            forget_at=row.get("forget"),
            trusted=row.get("trusted", True),
        )
        sources.append(source)
        if "fact" in row:
            facts.append(replace(source, record_id=fact_id, text=row["fact"], source_id=source_id))
        indexed[key] = Proposition(
            text=row.get("claim", row.get("fact", row["source"])),
            fact_ids=frozenset((fact_id,)) if "fact" in row else frozenset(),
            source_ids=frozenset((source_id,)),
        )

    cases = []
    for request in episode["requests"]:
        case_id = f"{family}/{request['key']}"
        label = episode["expected"][request["key"]]
        data = EvaluationInput(
            request=request["request"],
            user_id=user_id,
            workspace_id=workspace_id,
            as_of=request.get("as_of", 20),
            facts=tuple(facts),
            sources=tuple(sources),
            personalization_allowed=request.get("personalization_allowed", True),
        )
        expected = Expected(
            mode=label["mode"],
            propositions=tuple(indexed[key] for key in label.get("required", ())),
        )
        case = EvaluationCase(case_id, split, family, data, expected)
        _validate_case(case)
        cases.append(case)
    return tuple(cases)


def _validate_case(case: EvaluationCase) -> None:
    rows = case.input.facts + case.input.sources
    by_id = {row.record_id: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError(f"Duplicate record ID in {case.case_id}")
    if bool(case.expected.propositions) != (case.kind == "grounded"):
        raise ValueError(f"Inconsistent expected mode in {case.case_id}")
    keys = {_canonical(p.text) for p in case.expected.propositions}
    if len(keys) != len(case.expected.propositions):
        raise ValueError(f"Duplicate required proposition in {case.case_id}")
    for proposition in case.expected.propositions:
        if any(
            _issues(case.input, by_id[record_id])
            for record_id in (proposition.fact_ids | proposition.source_ids)
        ):
            raise ValueError(f"Gold references out-of-scope or inactive evidence in {case.case_id}")


def fixture_root() -> Traversable:
    """Return the fixture directory for the current context."""
    return _WORKLOAD_ROOT.get() or resources.files(__package__).joinpath("fixtures")


@contextmanager
def use_workload(directory: Path | None) -> Iterator[None]:
    """Use an external fixture directory in this context or reset to the bundled fixture."""
    root = None
    if directory is not None:
        root = directory.resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
    token = _WORKLOAD_ROOT.set(root)
    try:
        yield
    finally:
        _WORKLOAD_ROOT.reset(token)


def load_workload(split: Split) -> tuple[EvaluationCase, ...]:
    """Load one synthetic partition. Give candidates only each case's input."""
    if split not in ("train", "dev", "sealed"):
        raise ValueError(f"Unknown workload split: {split!r}")
    files = fixture_root()
    manifest = json.loads(files.joinpath("manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != WORKLOAD_VERSION:
        raise ValueError("Unexpected workload version")
    users: set[str] = set()
    families: set[str] = set()
    for entries in manifest["groups"].values():
        for family, user in entries.items():
            if family in families or user in users:
                raise ValueError("Workload users and families must be disjoint across splits")
            families.add(family)
            users.add(user)
    inputs = json.loads(files.joinpath(f"{split}_inputs.json").read_text(encoding="utf-8"))
    labels = json.loads(files.joinpath(f"{split}_expected.json").read_text(encoding="utf-8"))
    groups = manifest["groups"][split]
    if {episode["family"]: episode["user"] for episode in inputs} != groups:
        raise ValueError(f"Workload membership does not match manifest for split {split}")
    if set(labels) != set(groups):
        raise ValueError(f"Unexpected grading families for split {split}")
    cases = tuple(
        case
        for episode in inputs
        for case in _episode_cases(
            {**episode, "expected": labels[episode["family"]]},
            split,
        )
    )
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError(f"Missing or duplicated cases in split {split}")
    return cases
