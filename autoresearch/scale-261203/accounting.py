"""Reconcile this campaign from the shared provider ledger without counting replayed responses."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from gluomem_bench.optimization import campaign


def snapshot():
    uri = campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """
            SELECT run, COUNT(actual) AS settled_calls, COUNT(*) - COUNT(actual) AS open_calls,
                   SUM(COALESCE(actual, 0)) AS settled_microusd,
                   SUM(CASE WHEN actual IS NULL THEN held ELSE 0 END) AS held_microusd,
                   SUM(COALESCE(prompt, 0)) AS input_tokens,
                   SUM(COALESCE(completion, 0)) AS output_tokens,
                   COUNT(DISTINCT CASE WHEN actual IS NOT NULL THEN receipt END) AS receipts
            FROM optimization_usage JOIN calls USING(id)
            WHERE run LIKE 'dec03-scale-%'
            GROUP BY run ORDER BY run
            """
        ).fetchall()
        distinct_receipts = db.execute(
            "SELECT COUNT(DISTINCT receipt) FROM optimization_usage JOIN calls USING(id) "
            "WHERE run LIKE 'dec03-scale-%' AND actual IS NOT NULL"
        ).fetchone()[0]
        methods = db.execute(
            "SELECT model, accounting, COUNT(*) AS calls, SUM(actual) AS accounted_microusd, "
            "SUM(prompt) AS input_tokens, SUM(completion) AS output_tokens "
            "FROM optimization_usage JOIN calls USING(id) "
            "WHERE run LIKE 'dec03-scale-%' AND actual IS NOT NULL "
            "GROUP BY model, accounting ORDER BY model, accounting"
        ).fetchall()
    runs = [dict(row) for row in rows]
    totals = {key: sum(r[key] for r in runs) for key in runs[0] if key != "run"}
    if totals["settled_calls"] != distinct_receipts:
        raise ValueError("A settled call lacks a unique receipt across the campaign")
    return {
        "reader_model": campaign.STUDENT,
        "iteration_cap_usd": 12,
        "totals": totals,
        "runs": runs,
        "accounting_methods": [dict(row) for row in methods],
        "shared_budget": campaign.budget_report(campaign.DEFAULT_LEDGER),
    }


if __name__ == "__main__":
    result = snapshot()
    campaign.write_json(Path(__file__).with_name("accounting.json"), result)
    print(json.dumps({"totals": result["totals"], "shared": result["shared_budget"]}))
