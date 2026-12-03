"""Read the incremental iteration spend and remaining shared budget from the provider ledger."""

import sqlite3
from contextlib import closing
from pathlib import Path

from gluomem_bench.optimization import campaign


def snapshot():
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        runs = [
            dict(r)
            for r in db.execute(
                """
            SELECT run, COUNT(actual) AS completed, COUNT(*)-COUNT(actual) AS open_calls,
                   SUM(COALESCE(actual,0)) AS microusd,
                   SUM(CASE WHEN actual IS NULL THEN held ELSE 0 END) AS held_microusd,
                   SUM(COALESCE(prompt,0)) AS input_tokens,
                   SUM(COALESCE(completion,0)) AS output_tokens
            FROM optimization_usage JOIN calls USING(id) WHERE run LIKE ?
            GROUP BY run ORDER BY run
            """,
                ("dec03-compact-%",),
            )
        ]
        receipts = db.execute(
            "SELECT COUNT(DISTINCT receipt) FROM optimization_usage JOIN calls USING(id) "
            "WHERE run LIKE ? AND actual IS NOT NULL",
            ("dec03-compact-%",),
        ).fetchone()[0]
    total = {k: sum(r[k] for r in runs) for k in runs[0] if k != "run"}
    if total["completed"] != receipts:
        raise ValueError("Expected a unique provider receipt for every completed call")
    return dict(
        totals=total, runs=runs, shared_budget=campaign.budget_report(campaign.DEFAULT_LEDGER)
    )


if __name__ == "__main__":
    result = snapshot()
    campaign.write_json(Path(__file__).with_name("accounting.json"), result)
    print(result["totals"], result["shared_budget"])
