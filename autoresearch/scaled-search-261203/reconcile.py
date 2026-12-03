"""Reconcile the optimizer campaign and its three independent reader controls."""

import json
from pathlib import Path

from gluomem_bench.optimization import campaign
from gluomem_bench.optimization.scaled_campaign_report import (
    _meter_rows,
    _question,
    _question_audit,
    _stage,
    _usage,
)


def main():
    out = Path(__file__).resolve().parent
    run_ids = [
        f"dec03-scaled-{name}-v1"
        for name in (
            "rank",
            "outcomes",
            "dense",
            "empty-memory",
            "reader-reflection",
            "reader-reflection-recovery",
        )
    ]
    rows = _meter_rows(campaign.DEFAULT_LEDGER, run_ids)
    by_run = {name: _usage([row for row in rows if row["run"] == name]) for name in run_ids}
    if any(not value["requests"] for value in by_run.values()):
        raise ValueError("A campaign run has no ledger entries")
    roster = json.loads((out / "panels.json").read_text(encoding="utf-8"))
    allowed = {
        (case["dataset"], case["example"])
        for phase in ("discovery", "validation", "confirmation")
        for case in roster[phase]
    }
    actual = {_question(row["case_id"]) for row in rows if _stage(row) != "teacher"}
    audit = _question_audit(rows)
    total = _usage(rows)
    if actual != allowed or not audit["pass"]:
        raise ValueError("Charged campaign scope differs from its authorized roster")
    if total["settled_usd_or_teacher_ceiling"] + total["pending_usd_ceiling"] > 12:
        raise ValueError("Iteration spend exceeded authorization")
    campaign.write_json(
        out / "combined-spend.json",
        {
            "question_audit": audit,
            "all_student_case_ids_match_frozen_roster": True,
            "by_run": by_run,
            "by_stage": {
                stage: _usage([row for row in rows if _stage(row) == stage])
                for stage in sorted({_stage(row) for row in rows})
            },
            "iteration": total,
            "iteration_ceiling_usd": 12,
            "campaign_ceiling_usd": 50,
            "shared_budget": campaign.budget_report(campaign.DEFAULT_LEDGER),
        },
    )


if __name__ == "__main__":
    main()
