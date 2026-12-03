"""Continue the frozen temporal experiment without re-sending interrupted requests."""

import hashlib
import sys
from contextlib import closing
from pathlib import Path

from . import action_transfer as trial
from . import campaign, decision_reader, temporal_combination
from .chrono_reader import open_ledger, sha

live_read = trial.live_read


def reconciled_read(place, phase, jobs, manifest):
    ledger = open_ledger(sha(manifest), trial.RUN, trial.CAP)
    responses = place / "responses.jsonl"
    persisted = decision_reader.read_rows(responses) if responses.exists() else []
    recorded = {row["key"] for row in persisted}
    by_hash = {
        hashlib.sha256(key.encode()).hexdigest(): key for key in jobs
    }
    with closing(ledger.connect()) as db:
        visited = db.execute(
            "SELECT candidate_hash, calls.id, receipt, actual, held "
            "FROM calls JOIN optimization_usage USING(id) "
            "WHERE run=? AND stage=? ORDER BY calls.id",
            (trial.RUN, phase),
        ).fetchall()
    lost = []
    for candidate_hash, row_id, receipt, actual, held in visited:
        key = by_hash[candidate_hash]
        if key not in recorded:
            lost.append({
                "key": key, "ledger_row": row_id, "receipt": receipt,
                "actual_microdollars": actual,
                "unsettled_reservation_microdollars": held if actual is None else 0,
            })
    if lost:
        campaign.write_json(place / "interrupted-before-persist.json", lost)
        for item in lost:
            key = item["key"]
            decision_reader.append(responses, {
                "key": key, "id": jobs[key][0], "answer": "",
                "status": "interrupted_before_persist",
            })
    responses, fees = live_read(place, phase, jobs, manifest)
    # Pending reservations remain fully accounted by usage.json; the per-answer
    # settled cost excludes unsettled reservations.
    return responses, {
        key: (*row[:-1], row[-1] if row[-1] is not None else 0)
        for key, row in fees.items()
    }


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in {"stress", "blind"}:
        raise SystemExit(f"Usage: {Path(__file__).name} {{stress|blind}}")
    trial.live_read = reconciled_read
    temporal_combination.execute(sys.argv[1], offline=False)
