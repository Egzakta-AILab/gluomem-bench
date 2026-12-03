import json
from dataclasses import asdict
from pathlib import Path

import pytest

from gluomem_bench.optimization import scaled_campaign_report as report
from gluomem_bench.optimization.multitask_objective import TaskKey
from gluomem_bench.optimization.scaled_rank import BASE


def _grades(roster, values):
    return {
        key: {"value": value, "metric": "native", "protocol": "native", "status": "scored"}
        for key, value in zip(roster, values, strict=True)
        if value is not None
    }


def _reader(n, *, tokens=100, cost=0.1):
    return {
        "requests": n,
        "settled": n,
        "request_questions": n,
        "total_tokens": tokens,
        "settled_usd_or_teacher_ceiling": cost,
    }


def test_quality_gain_cannot_hide_family_loss_or_cost_growth():
    roster = tuple(
        TaskKey(family, "task", f"group-{idx}", f"q-{idx}")
        for idx, family in enumerate(("one", "one", "two", "two"))
    )
    old = _grades(roster, [0.6, 0.6, 0.5, 0.5])
    new = _grades(roster, [0.5, 0.5, 0.9, 0.9])
    result = report._compare(
        roster, old, new, _reader(4), _reader(4, cost=0.112), report.robustness
    )
    assert result["overall"]["benchmark_task_group_macro_delta"] == pytest.approx(0.15)
    assert result["datasets"]["one"]["losses"] == 2
    assert result["datasets"]["two"]["wins"] == 2
    assert result["leave_one_group_out"]["tested_exclusions"] == 4
    assert not result["gates"]["no_family_drops_over_5pp"]
    assert not result["gates"]["reader_spend_growth_at_most_10pct"]
    assert result["gates"]["reader_token_growth_at_most_10pct"]
    assert not result["passes_comparison"]


def test_missing_grade_bounds_are_group_balanced_and_gate_promotion():
    roster = (
        TaskKey("one", "task", "large", "one"),
        TaskKey("one", "task", "large", "two"),
        TaskKey("one", "task", "small", "three"),
    )
    old = _grades(roster, [0.5, 0.5, 0.5])
    new = _grades(roster, [0.6, 0.6, None])
    result = report._compare(roster, old, new, _reader(3), _reader(3), report.robustness)
    assert result["datasets"]["one"]["baseline_only"] == 1
    assert result["overall"]["benchmark_task_group_macro_delta"] == pytest.approx(0.1)
    assert result["objective_missing_bounds"]["benchmark_task_group_macro"] == pytest.approx(
        [-0.2, 0.3]
    )
    assert not result["gates"]["missing_outcomes_cannot_reverse_macro"]


def test_question_audit_deduplicates_reader_and_grader_and_bounds_pending():
    rows = [
        {"role": "student", "stage": "joint.answer", "case_id": "train/one/a", "actual": 1},
        {"role": "student", "stage": "joint.grade", "case_id": "train/one/a", "actual": 1},
        {"role": "student", "stage": "joint.answer", "case_id": "dev/one/b", "actual": None},
        {"role": "teacher", "stage": "scaled.reflect.ada", "case_id": "", "actual": 5},
    ]
    audit = report._question_audit([{**row, "run": "r"} for row in rows])
    assert audit["unique_dispatched"] == 2
    assert audit["unique_positive_charge"] == 1
    assert audit["bounds_unique_paid_including_pending"] == [1, 2]
    assert audit["unscoped_requests"] == {"teacher": 1}
    assert audit["pass"]


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_candidate_aliases_share_arm_receipts_in_frozen_replay(tmp_path, monkeypatch):
    live = tmp_path / "live"
    live.mkdir()
    old = {"reader": "seed", "retrieval": "base"}
    new = {"reader": "direct", "retrieval": "base"}
    selection = {"selected": "gepa", "top_challenger": "gepa"}
    rosters = {
        phase: [TaskKey("one", "task", f"{phase}-g", f"{phase}-q")]
        for phase in ("discovery", "validation", "confirmation")
    }
    instructions = {"seed": "Original", "direct": "Direct"}
    _write(
        live / "outcomes-manifest.json",
        {
            "reader_instructions": instructions,
            "rank_policies": {"base": BASE},
            "rank_aliases": {"base": "base"},
            "rosters": {name: [asdict(k) for k in keys] for name, keys in rosters.items()},
        },
    )
    _write(
        live / "confirmation-manifest.json",
        {
            "frozen_arms": {"base": old, "gepa": new, "ada": new},
        },
    )
    _write(live / "validation-results.json", {"selection": selection})
    starts, trials, usage, aggregates = [], [], [], {}
    key = rosters["confirmation"][0]
    for idx, (name, policy, value) in enumerate((("base", old, 0.5), ("gepa", new, 0.8))):
        arm = f"outcome.confirmation.{idx:02d}"
        candidate = report.hashlib.sha256(
            report._configuration_key(
                {
                    "instructions": instructions[policy["reader"]],
                    "program": BASE,
                }
            ).encode()
        ).hexdigest()
        starts.append({"arm": arm, "configuration": policy, "candidate": candidate})
        grade = _grades([key], [value])[key]
        trials.append({**asdict(key), **grade, "arm": arm, "candidate": candidate, "ask_ms": 6})
        aggregates[name] = {
            "arm": arm,
            "macro_fitness": value,
            "datasets": {"one": value},
            "missing": 0,
        }
        usage.append(
            {
                "run": report.RUNS[1],
                "role": "student",
                "stage": f"joint.answer.{arm}",
                "case_id": f"dev/{key.dataset}/{key.example}",
                "candidate_hash": candidate,
                "elapsed_ms": 5,
                "accounting": "provider_receipt",
                "actual": 1,
                "held": 20,
                "prompt": 20,
                "completion": 5,
                "served_model": "test",
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "standard_estimate_micros": None,
            }
        )
    for name, rows in (("candidate-starts.jsonl", starts), ("trials.jsonl", trials)):
        (live / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _write(
        live / "outcomes-result.json",
        {
            "confirmation_unique_arms": 2,
            "confirmation": {**aggregates, "ada": aggregates["gepa"]},
        },
    )
    monkeypatch.setattr(report, "_meter_rows", lambda _: usage)
    result = report.replay(tmp_path, Path("stub-ledger"))
    assert result["status"] == "complete"
    confirmation = result["phases"]["confirmation"]
    alias = confirmation["alias_to_shared_arm"]["gepa"]
    assert confirmation["alias_to_shared_arm"]["ada"] == alias
    assert confirmation["paired_against_baseline"][alias]["passes_comparison"]
    assert result["campaign_question_audit"]["unique_positive_charge"] == 1
    assert report.guard_frozen_rank_policies(tmp_path)["policies"]["base"]["pass"]
