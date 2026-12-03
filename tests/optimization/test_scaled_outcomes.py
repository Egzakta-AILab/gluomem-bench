from __future__ import annotations

import json

import pytest

from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample
from gluomem_bench.optimization.scaled_ada import DEFAULT_PYTHON
from gluomem_bench.optimization.scaled_outcomes import _choose, run_outcomes
from gluomem_bench.optimization.scaled_rank import BASE


def test_outcome_selection_keeps_baseline_when_top_challenger_harms_a_family():
    def result(retrieval, family_scores):
        return {
            "configuration": {"retrieval": retrieval, "reader": "seed"},
            "datasets": dict(zip("ab", family_scores, strict=True)),
            "fitness": 0.8 * (sum(family_scores) / 2) + 0.2 * min(family_scores),
        }

    base = result("base", (0.6, 0.6))
    unsafe = result("ada", (0.98, 0.54))
    selection = _choose({"base": base, "manual": base, "random": base, "gepa": base, "ada": unsafe})
    assert selection["selected"] == "base"
    assert selection["top_challenger"] == "ada"
    assert not selection["screen"]["ada"]["passes"]


@pytest.mark.skipif(not DEFAULT_PYTHON.is_file(), reason="Separate SkyDiscover environment missing")
def test_outcome_campaign_freezes_phases_and_journals_reader_failures(tmp_path):
    units = (ContextUnit("one", "Amber is preserved in this relevant record."),)

    def panel(stage, count):
        return tuple(
            MemorySample(
                dataset="locomo",
                task="question",
                id=f"{stage}-{i}",
                group=f"{stage}-{i}",
                split=stage,
                query="Amber retrieval",
                units=units,
            )
            for i in range(count)
        )

    class Grader:
        def score(self, sample, answer, judge):
            return {
                "value": float(answer == "good"),
                "metric": "accuracy",
                "protocol": "mock",
                "status": "scored",
                "judge_calls": 0,
            }

    def model(messages, *, max_output_tokens):
        request = json.loads(messages[-1]["content"])["request"]
        assert request == "Amber retrieval"
        if messages[0]["content"].startswith("Use the supplied records to answer each"):
            raise TimeoutError("synthetic reader timeout")
        return "good"

    nominees = {
        "base": BASE,
        "manual": BASE | {"ranker": "char"},
        "random": BASE | {"ranker": "phrase"},
        "gepa": BASE | {"ranker": "window1"},
        "ada": BASE | {"ranker": "word_char"},
    }
    result = run_outcomes(
        panel("train", 64),
        panel("dev", 128),
        panel("test", 448),
        nominees,
        model,
        Grader(),
        tmp_path,
        python=DEFAULT_PYTHON,
    )
    discovery = json.loads((tmp_path / "discovery-results.json").read_text(encoding="utf-8"))
    assert len(discovery["random"]["evaluations"]) == 8
    assert discovery["gepa"]["distinct_evaluations"] == 8
    assert len(discovery["ada"]["evaluations"]) == 8
    assert len(discovery["deduplicated_trials"]) <= 20
    assert result["selection"]["selected"] == "base"
    frozen = json.loads((tmp_path / "confirmation-manifest.json").read_text(encoding="utf-8"))
    assert result["confirmation_unique_arms"] == len(
        {json.dumps(policy, sort_keys=True) for policy in frozen["frozen_arms"].values()}
    )
    assert frozen["frozen_arms"]["manual"] == {"reader": "seed", "retrieval": "manual"}
    assert result["confirmation"]["base"]["fitness"] == 1.0
    trials = [json.loads(line) for line in (tmp_path / "trials.jsonl").read_text().splitlines()]
    failures = [row for row in trials if row["status"] == "reader_failed"]
    assert failures
    assert all(row["failure_type"] == "TimeoutError" and row["value"] is None for row in failures)
    assert sum(row["arm"] == "outcome.confirmation.00" for row in trials) == 448
    assert max(row["bytes"] for row in trials) <= 4096
