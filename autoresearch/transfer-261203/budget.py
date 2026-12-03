"""Reconcile this iteration once from its actual shared ledger rows."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from gluomem_bench.optimization import campaign

RUNS = (
    "dec03-transfer-action-v1",
    "dec03-transfer-action-recovery-v1",
    "dec03-transfer-carry-552e115b7a2b",
    "dec03-conversation-public-pilot-v1",
    "dec03-transfer-action-stress-v1",
    "dec03-transfer-turn-reflection-v1",
    "dec03-transfer-qmsum-v1",
    "dec03-chat-holdout-f941c305209a",
    "dec03-transfer-mixed-turn-v1",
    "dec03-transfer-efficiency-v1",
)


def main():
    ledger = campaign.DEFAULT_LEDGER
    placeholders = ",".join("?" for _ in RUNS)
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        by_run = [
            dict(row)
            for row in db.execute(
                f"""SELECT run, role, COUNT(*) AS ledger_entries,
                         COUNT(CASE WHEN actual > 0 THEN 1 END) AS positive_charges,
                         COALESCE(SUM(actual), 0) AS accounted_microusd,
                         SUM(CASE WHEN actual IS NULL THEN held ELSE 0 END) AS held_microusd,
                         COALESCE(SUM(prompt), 0) AS input_tokens,
                         COALESCE(SUM(completion), 0) AS output_tokens
                    FROM optimization_usage JOIN calls USING(id)
                   WHERE run IN ({placeholders}) GROUP BY run, role ORDER BY run, role""",
                RUNS,
            )
        ]
    if {row["run"] for row in by_run} != set(RUNS):
        raise ValueError("An iteration run is absent from the shared ledger")
    result = {
        "iteration": {
            k: sum(row[k] for row in by_run)
            for k in (
                "ledger_entries",
                "positive_charges",
                "accounted_microusd",
                "held_microusd",
                "input_tokens",
                "output_tokens",
            )
        },
        "by_run": by_run,
        "shared_campaign": campaign.budget_report(ledger),
        "accounting": "OpenRouter receipts plus a conservative ceiling for the OpenAI teacher.",
    }
    campaign.write_json(Path(__file__).with_name("budget.json"), result)
    print(json.dumps({"iteration": result["iteration"], "campaign": result["shared_campaign"]}))


if __name__ == "__main__":
    main()
