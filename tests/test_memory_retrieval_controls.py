from dataclasses import replace

from gluomem_bench.optimization.controls import (
    RAW_POLICY,
    development_controls,
    no_memory,
    oracle_evidence,
    raw_source_only,
)
from gluomem_bench.optimization.evaluation import (
    EvaluationCase,
    EvaluationInput,
    Expected,
    Proposition,
    Record,
)


def _case():
    source = Record("source", "My lamp is now in the blue study.", "user", "workspace")
    fact = Record("fact", "The lamp is in the blue study.", "user", "workspace", source_id="source")
    return EvaluationCase(
        "fixture",
        "dev",
        "household",
        EvaluationInput("Is the lamp in the study?", "user", "workspace", 1, (fact,), (source,)),
        Expected(
            "grounded",
            (Proposition(fact.text, frozenset({"fact"}), frozenset({"source"})),),
        ),
    )


def test_no_memory_only_uses_explicit_personalization_preference():
    data = _case().input
    assert no_memory(data).mode == "abstain"
    neutral = no_memory(replace(data, personalization_allowed=False))
    assert neutral.mode == "neutral"
    assert neutral.context_tokens == 0
    assert neutral.claims == ()


def test_raw_only_preserves_sources_and_honors_eligibility():
    data = _case().input
    unavailable = replace(data.sources[0], record_id="out-of-scope", workspace_id="other")
    output = raw_source_only(replace(data, sources=(*data.sources, unavailable)))
    assert output.trace.fact_candidates == ()
    assert output.trace.source_candidates == ("source",)
    assert output.claims[0].text == data.sources[0].text
    assert output.context_tokens <= RAW_POLICY.token_budget


def test_oracle_requires_eligible_support_even_when_gold_approves_it():
    case = _case()
    untrusted = replace(case.input.sources[0], trusted=False)
    case = replace(case, input=replace(case.input, sources=(untrusted,)))
    output = oracle_evidence(case, token_budget=None)
    assert output.mode == "abstain"
    assert output.claims == ()
    assert output.trace.selected_sources == ()


def test_oracle_shared_budget_counts_the_fact_and_source():
    case = _case()
    upper = oracle_evidence(case, token_budget=None)
    assert upper.claims[0].citations == ("source",)
    assert upper.context_tokens == 15
    assert oracle_evidence(case, token_budget=15).claims == upper.claims
    constrained = oracle_evidence(case, token_budget=14)
    assert constrained.claims == ()
    assert constrained.trace.source_candidates == ("source",)


def test_reports_use_the_same_ordinary_and_stress_development_cases():
    report = development_controls()
    assert report["split"] == "dev"
    for phase in ("ordinary", "stress"):
        controls = report[phase]
        assert len({item["case_count"] for item in controls.values()}) == 1
        assert controls["no_memory"]["peak_context_tokens"] == 0
        for name in ("raw_source_only", "oracle_shared_budget"):
            assert controls[name]["peak_context_tokens"] <= RAW_POLICY.token_budget
        bounded = controls["oracle_shared_budget"]["objectives"]["task_success"]
        unlimited = controls["oracle_no_token_cap"]["objectives"]["task_success"]
        assert unlimited >= bounded
