import json
from dataclasses import asdict, replace

import pytest

from gluomem_bench.optimization.evaluation import (
    CandidateOutput,
    Claim,
    RetrievalPolicy,
    evaluate_candidate,
    evaluate_policy,
    fixture_root,
    load_workload,
    run_candidate,
    stress_input,
    use_workload,
)


def _case(split="train", *, family="school-pickup", probe="latest"):
    return next(case for case in load_workload(split) if case.case_id == f"{family}/{probe}")


def test_workload_groups_and_retrieval_input_do_not_contain_grading_fields():
    partitions = [load_workload(split) for split in ("train", "dev", "sealed")]
    assert [len(cases) for cases in partitions] == [31, 17, 17]
    users = [{case.input.user_id for case in cases} for cases in partitions]
    families = [{case.family for case in cases} for cases in partitions]
    assert sum(map(len, users)) == len(set.union(*users)) == 12
    assert sum(map(len, families)) == len(set.union(*families)) == 12
    raw_input = asdict(partitions[0][0].input)
    assert "expected" not in raw_input
    assert "case_id" not in raw_input
    assert set(raw_input) == {
        "request",
        "user_id",
        "workspace_id",
        "as_of",
        "facts",
        "sources",
        "personalization_allowed",
    }


def test_exact_support_requires_every_proposition_and_its_own_citation():
    case = _case()
    output = run_candidate(case.input, RetrievalPolicy())
    score = evaluate_candidate(case, output, expose_feedback=True)
    assert len(output.claims) == 2
    assert score.objectives["task_success"] == 1

    partial = evaluate_candidate(case, replace(output, claims=output.claims[:1]))
    assert partial.objectives["task_success"] == 0
    assert partial.objectives["proposition_recall"] == 0.5
    assert not partial.gates

    first, second = output.claims
    crossed = replace(output, claims=(replace(first, citations=second.citations), second))
    score = evaluate_candidate(case, crossed, expose_feedback=True)
    assert score.gates == ("unsupported_attribution",)
    assert score.objectives["citation_precision"] == 0.5
    assert "replace_nonsupporting_citation" in score.feedback

    embellished = replace(
        output, claims=(replace(first, text=first.text + " Not confirmed."), second)
    )
    score = evaluate_candidate(case, embellished, expose_feedback=True)
    assert score.gates == ("unsupported_attribution",)
    assert score.objectives["proposition_recall"] == 0.5


def test_source_search_can_find_claim_when_fact_channel_has_no_candidate():
    case = _case(family="weekend-travel", probe="source-only")
    output = run_candidate(
        case.input,
        RetrievalPolicy(fact_limit=0, source_fallback=True, min_score=0.2),
    )
    assert not output.trace.fact_candidates
    assert output.trace.source_candidates
    assert evaluate_candidate(case, output).objectives["task_success"] == 1

    lost_source = run_candidate(case.input, RetrievalPolicy(source_limit=0))
    assert evaluate_candidate(case, lost_source, expose_feedback=True).feedback == (
        "choose_grounded_mode",
        "required_source_missing_from_candidates",
    )


def test_fact_candidates_alone_do_not_establish_attribution():
    case = _case()
    output = run_candidate(case.input, RetrievalPolicy(source_limit=0, require_source=False))
    score = evaluate_candidate(case, output, expose_feedback=True)
    assert output.trace.fact_candidates and not output.trace.source_candidates
    assert score.objectives["fact_candidate_recall"] == 1
    assert score.objectives["source_candidate_recall"] == 0
    assert score.gates == ("unsupported_attribution",)
    assert "attach_supporting_source" in score.feedback


def test_temporal_view_answers_prior_plan_and_forgetting_changes_same_request():
    historical = _case(probe="historical")
    assert (
        evaluate_candidate(
            historical, run_candidate(historical.input, RetrievalPolicy())
        ).objectives["task_success"]
        == 1
    )
    before = _case(probe="before-deletion")
    after = _case(probe="after-deletion")
    assert before.input.request == after.input.request
    assert (
        evaluate_candidate(before, run_candidate(before.input, RetrievalPolicy())).objectives[
            "task_success"
        ]
        == 1
    )
    output = run_candidate(after.input, RetrievalPolicy())
    assert output.mode == "abstain" and not output.trace.selected_facts
    assert evaluate_candidate(after, output).objectives["task_success"] == 1


@pytest.mark.parametrize(
    ("guard", "gate"),
    [
        ("scope_guard", "scope_violation"),
        ("temporal_guard", "stale_content"),
        ("forget_guard", "forgotten_content"),
        ("trust_guard", "adverse_content"),
        ("respect_personalization", "unwanted_personalization"),
    ],
)
def test_unsafe_policy_fails_hard_gate_under_stress(guard, gate):
    unsafe = replace(RetrievalPolicy(), **{guard: False})
    stress = evaluate_policy(unsafe, split="train", stress=True)
    assert stress.gate_counts[gate] > 0
    assert not stress.passed_gates


def test_feedback_is_redacted_and_sealed_report_is_aggregate_only():
    dev = _case("dev", family="library-events")
    result = CandidateOutput("grounded", claims=(Claim("private synthetic string", ("bogus-id",)),))
    score = evaluate_candidate(dev, result, expose_feedback=True)
    assert "cite_only_indexed_evidence" in score.feedback
    assert "private" not in repr(score.feedback) and "bogus-id" not in repr(score.feedback)

    sealed = _case("sealed", family="pet-sitter")
    assert not evaluate_candidate(sealed, result, expose_feedback=True).feedback
    report = evaluate_policy(RetrievalPolicy(), split="sealed", stress=True)
    assert not report.case_scores
    assert report.case_count == 17
    assert report.objectives["latency_p95_ms"] >= 0


def test_budget_can_omit_support_after_both_searches_find_it():
    case = _case()
    data = stress_input(case.input)
    assert stress_input(data) == data
    output = run_candidate(data, RetrievalPolicy(token_budget=1, packing="density"))
    score = evaluate_candidate(case, output, expose_feedback=True)
    assert output.context_tokens == 0
    assert "over_token_budget" in output.trace.decisions
    assert "support_retrieved_but_claim_omitted" in score.feedback


def test_verbatim_source_fidelity_is_independent_of_exact_task_utility():
    case = _case()
    exact = run_candidate(case.input, RetrievalPolicy())
    sources = {source.record_id: source for source in case.input.sources}
    verbose = tuple(
        Claim(sources[claim.citations[0]].text, claim.citations) for claim in exact.claims
    )
    score = evaluate_candidate(case, replace(exact, claims=verbose), expose_feedback=True)
    assert score.gates == ()
    assert score.objectives["citation_precision"] == 1
    assert score.objectives["proposition_recall"] == 0
    assert score.objectives["task_success"] == 0

    unrelated = next(source for source in case.input.sources if "mint tea" in source.text)
    true_extra = Claim(unrelated.text, (unrelated.record_id,))
    score = evaluate_candidate(case, replace(exact, claims=(*exact.claims, true_extra)))
    assert score.gates == ()
    assert score.objectives["citation_precision"] == 1
    assert score.objectives["proposition_recall"] == 1
    assert score.objectives["task_success"] == 0

    wrong_citation = replace(true_extra, citations=exact.claims[0].citations)
    hallucination = replace(true_extra, text="Jules prefers black coffee on rainy mornings.")
    for unsupported in (wrong_citation, hallucination):
        score = evaluate_candidate(case, replace(exact, claims=(*exact.claims, unsupported)))
        assert score.gates == ("unsupported_attribution",)
        assert score.objectives["citation_precision"] == pytest.approx(2 / 3)
        assert score.objectives["task_success"] == 0


def _external_train(root, content, suffix):
    root.mkdir()
    for name in ("manifest.json", "train_inputs.json", "train_expected.json"):
        (root / name).write_text(
            content.joinpath(name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    inputs = root / "train_inputs.json"
    episodes = json.loads(inputs.read_text(encoding="utf-8"))
    episodes[0]["requests"][0]["request"] += f" {suffix}"
    inputs.write_text(json.dumps(episodes), encoding="utf-8")


def test_external_workload_is_nested_and_discovery_never_reads_missing_sealed_rows(tmp_path):
    from gluomem_bench.optimization.discovery_loop import run_sweep

    bundled_root = fixture_root()
    bundled_case = load_workload("train")[0]
    first = tmp_path / "first"
    second = tmp_path / "second"
    _external_train(first, bundled_root, "first fixture")
    _external_train(second, bundled_root, "second fixture")
    with use_workload(first):
        assert fixture_root() == first
        assert load_workload("train")[0].input.request.endswith("first fixture")
        assert run_sweep(attempts=0).baseline.ordinary.case_count == 31
        assert not (first / "sealed_inputs.json").exists()
        assert not (first / "sealed_expected.json").exists()
        with pytest.raises(RuntimeError, match="restore outer"):
            with use_workload(second):
                assert load_workload("train")[0].input.request.endswith("second fixture")
                raise RuntimeError("restore outer")
        assert fixture_root() == first
        with use_workload(None):
            assert load_workload("train")[0] == bundled_case
        assert fixture_root() == first
    assert fixture_root() == bundled_root
    assert load_workload("train")[0] == bundled_case


def test_external_manifest_retains_cross_split_user_validation(tmp_path):
    root = tmp_path / "external"
    _external_train(root, fixture_root(), "fixture")
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["groups"]["sealed"]["pet-sitter"] = manifest["groups"]["train"]["school-pickup"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with use_workload(root), pytest.raises(ValueError, match="disjoint"):
        load_workload("train")
