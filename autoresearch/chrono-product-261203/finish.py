"""Verify both frozen panels and write the chronological campaign scorecard."""

import csv
from pathlib import Path

from gluomem_bench.optimization import campaign
from gluomem_bench.optimization.chrono_reader import read_json


def main():
    root = Path(__file__).resolve().parent
    cases = set()
    summaries = {}
    with (root / "chronological-results.tsv").open("w", encoding="utf-8", newline="") as file:
        tsv = csv.writer(file, delimiter="\t")
        tsv.writerow(
            (
                "panel",
                "arm",
                "correct",
                "actions",
                "write_usd",
                "read_usd",
                "lifetime_usd",
                "input_tokens",
                "output_tokens",
                "p95_lookup_plus_reader_ms",
            )
        )
        for panel, expected, directory in (
            ("short", 108, root),
            ("interference", 36, root / "stress"),
        ):
            data, life = (
                read_json(directory / "results.json"),
                read_json(directory / "lifetime.json"),
            )
            test_ids = set(read_json(directory / "holdout-gold.json"))
            if (
                len(test_ids) != expected
                or cases & test_ids
                or data["verified_arm_questions"] != expected * 8
            ):
                raise ValueError("Invalid external test coverage")
            cases |= test_ids
            summaries[panel] = {name: row["actions_correct"] for name, row in life["arms"].items()}
            for name, row in life["arms"].items():
                tsv.writerow(
                    (
                        panel,
                        name,
                        row["actions_correct"],
                        expected,
                        row["write_usd"],
                        row["read_usd"],
                        row["lifetime_usd"],
                        row["input_tokens"],
                        row["output_tokens"],
                        row["p95_ms"],
                    )
                )
    shared = campaign.budget_report(campaign.DEFAULT_LEDGER)
    final = read_json(root / "stress/results.json")
    actual = final["iteration"]
    if actual["pending_usd"] + actual["settled_usd"] > 12:
        raise ValueError("Chronological campaign exceeds its budget")
    campaign.write_json(
        root / "handoff.json",
        {
            "verdict": "VERIFIED",
            "product_decision": "retain incumbent",
            "fresh_final_questions": len(cases),
            "frozen_arm_question_pairs": len(cases) * 8,
            "results": summaries,
            "iteration_usage": actual,
            "by_run": final["by_run"],
            "global_budget": shared,
            "report": "../../docs/research/CHRONOLOGICAL_PRODUCT_TRIAL.md",
            "limitations": "Invented streams, few histories, recurring workflow templates and "
            "exact tool-argument contracts. Historical calls are explicit and opt-in.",
        },
    )


if __name__ == "__main__":
    main()
