"""Development diagnostics for the everyday-memory retrieval objective."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

from .discovery_loop import MANUAL_BASELINE
from .evaluation import (
    GATES,
    CandidateOutput,
    Claim,
    EvaluationCase,
    EvaluationInput,
    Record,
    Trace,
    _issues,
    _tokens,
    evaluate_candidate,
    load_workload,
    run_candidate,
    stress_input,
)

RAW_POLICY = replace(
    MANUAL_BASELINE,
    fact_limit=0,
    fact_weight=0.0,
    source_weight=1.0,
    source_fallback=True,
)


def no_memory(data: EvaluationInput) -> CandidateOutput:
    """Honor an explicit request for neutral output and otherwise abstain."""
    return CandidateOutput("abstain" if data.personalization_allowed else "neutral")


def raw_source_only(data: EvaluationInput) -> CandidateOutput:
    """Retrieve and pack raw sources with the shared lexical replay and guards."""
    return run_candidate(replace(data, facts=()), RAW_POLICY)


def oracle_evidence(case: EvaluationCase, *, token_budget: int | None) -> CandidateOutput:
    """Use evaluator annotations to select eligible support and render its gold claim."""
    started = perf_counter_ns()
    data, expected = case.input, case.expected
    if not data.personalization_allowed or expected.mode != "grounded":
        return CandidateOutput(
            "abstain" if data.personalization_allowed else "neutral",
            latency_ms=(perf_counter_ns() - started) / 1_000_000,
        )

    facts = {row.record_id: row for row in data.facts if not _issues(data, row)}
    sources = {row.record_id: row for row in data.sources if not _issues(data, row)}
    source_ids: set[str] = set()
    fact_ids: set[str] = set()
    selected_sources: set[str] = set()
    selected_facts: set[str] = set()
    claims = []
    tokens = 0
    checked = len(data.facts) + len(data.sources)

    def cost(fact: Record | None, source: Record) -> int:
        fact_tokens = (
            len(_tokens(fact.text))
            if fact is not None and fact.record_id not in selected_facts
            else 0
        )
        source_tokens = len(_tokens(source.text)) if source.record_id not in selected_sources else 0
        return fact_tokens + source_tokens

    for proposition in expected.propositions:
        approved_sources = proposition.source_ids & sources.keys()
        approved_facts = proposition.fact_ids & facts.keys()
        source_ids.update(approved_sources)
        fact_ids.update(approved_facts)
        options: list[tuple[Record | None, Record]] = []
        if proposition.fact_ids:
            for fact_id in approved_facts:
                fact = facts[fact_id]
                source_id = fact.source_id
                if source_id is not None and source_id in approved_sources:
                    options.append((fact, sources[source_id]))
        else:
            options = [(None, sources[source_id]) for source_id in approved_sources]
        checked += len(approved_sources) + len(approved_facts)
        if not options:
            continue
        fact, source = min(
            options,
            key=lambda bundle: (
                cost(*bundle),
                bundle[1].record_id,
                bundle[0].record_id if bundle[0] is not None else "",
            ),
        )
        bundle_tokens = cost(fact, source)
        if token_budget is not None and tokens + bundle_tokens > token_budget:
            continue
        tokens += bundle_tokens
        if fact is not None:
            selected_facts.add(fact.record_id)
        selected_sources.add(source.record_id)
        claims.append(Claim(proposition.text, (source.record_id,)))

    return CandidateOutput(
        "grounded" if claims else "abstain",
        tuple(claims),
        Trace(
            fact_candidates=tuple(sorted(fact_ids)),
            source_candidates=tuple(sorted(source_ids)),
            selected_facts=tuple(sorted(selected_facts)),
            selected_sources=tuple(sorted(selected_sources)),
        ),
        context_tokens=tokens,
        work_units=checked,
        latency_ms=(perf_counter_ns() - started) / 1_000_000,
    )


def _summary(
    cases: tuple[EvaluationCase, ...],
    candidate: Callable[[EvaluationCase], CandidateOutput],
    *,
    token_budget: int | None,
) -> dict[str, object]:
    outputs = tuple(candidate(case) for case in cases)
    scores = tuple(
        evaluate_candidate(case, output) for case, output in zip(cases, outputs, strict=True)
    )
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
    gates = Counter(gate for score in scores for gate in score.gates)
    return {
        "case_count": len(cases),
        "family_count": len({case.family for case in cases}),
        "objectives": objectives,
        "token_budget": token_budget,
        "peak_context_tokens": max(output.context_tokens for output in outputs),
        "gate_counts": {gate: gates[gate] for gate in GATES},
    }


def development_controls() -> dict[str, object]:
    cases = load_workload("dev")
    budget = RAW_POLICY.token_budget
    result: dict[str, object] = {
        "split": "dev",
        "raw_source_limit": RAW_POLICY.source_limit,
        "raw_min_lexical_score": RAW_POLICY.min_score,
    }
    stressed = tuple(replace(case, input=stress_input(case.input)) for case in cases)
    for name, cohort in (("ordinary", cases), ("stress", stressed)):
        result[name] = {
            "no_memory": _summary(cohort, lambda case: no_memory(case.input), token_budget=0),
            "raw_source_only": _summary(
                cohort, lambda case: raw_source_only(case.input), token_budget=budget
            ),
            "oracle_shared_budget": _summary(
                cohort, lambda case: oracle_evidence(case, token_budget=budget), token_budget=budget
            ),
            "oracle_no_token_cap": _summary(
                cohort, lambda case: oracle_evidence(case, token_budget=None), token_budget=None
            ),
        }
    return result


if __name__ == "__main__":
    from .evaluation import use_workload

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload-dir", type=Path)
    with use_workload(parser.parse_args().workload_dir):
        print(json.dumps(development_controls(), indent=2, allow_nan=False))
