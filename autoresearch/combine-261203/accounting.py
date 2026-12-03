"""Summarize paid branches and matched meeting readers from the common ledger."""

import hashlib
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import median

from gluomem_bench.optimization import campaign, decision_reader
from gluomem_bench.optimization import meeting_passages as study
from gluomem_bench.optimization import qmsum_live as live
from gluomem_bench.optimization import qmsum_transfer as meeting
from gluomem_bench.optimization.chrono_reader import sha
from gluomem_bench.optimization.scaled_campaign_report import _meter_rows

OUT = Path(__file__).resolve().parent


def meeting_readers():
    meetings, roster, train = study.dataset()
    receipts = {
        r["candidate_hash"]: r
        for r in _meter_rows(campaign.DEFAULT_LEDGER, (live.RUN, study.RUN))
        if r["stage"] in {"qmsum.reader", "combine.meeting.read"}
    }
    old = {
        (r["id"], r["arm"]): r["packet"]
        for r in decision_reader.read(meeting.PRIVATE / "packets.json")
    }
    new = decision_reader.read(study.PRIVATE / "packets.json")
    output = {}
    for arm in study.ARMS:
        charges = []
        for row in (r for r in roster if r["meeting"] not in train):
            ident = row["id"]
            question = meetings[row["meeting"]]["specific_query_list"][row["question"]]["query"]
            packet = new[ident] if arm == "passages" else old[ident, arm]
            payload = live.message(live.READER, {"question": question, "excerpts": packet})
            receipt = receipts[hashlib.sha256(sha([ident, payload]).encode()).hexdigest()]
            assert receipt["served_model"] == campaign.STUDENT and receipt["actual"] is not None
            charges.append(receipt)
        lat = sorted(r["elapsed_ms"] for r in charges)
        output[arm] = dict(
            cases=len(charges),
            input_tokens=sum(r["prompt"] for r in charges),
            output_tokens=sum(r["completion"] for r in charges),
            reader_usd=sum(r["actual"] for r in charges) / 1e6,
            reader_p50_ms=median(lat),
            reader_p95_ms=lat[math.ceil(0.95 * len(lat)) - 1],
        )
    return output


def main():
    with closing(sqlite3.connect(campaign.DEFAULT_LEDGER.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        runs = [
            dict(row)
            for row in db.execute("""
            SELECT run, count(*) AS entries, sum(coalesce(actual,0)) AS accounted_micros,
                   sum(CASE WHEN actual IS NULL THEN held ELSE 0 END) AS held_micros,
                   sum(coalesce(prompt,0) + coalesce(completion,0)) AS tokens
            FROM calls JOIN optimization_usage USING(id)
            WHERE run LIKE 'dec03-combine-%' GROUP BY run ORDER BY run
        """)
        ]
    result = dict(
        by_run=runs,
        iteration={
            k: sum(r[k] for r in runs)
            for k in ("entries", "accounted_micros", "held_micros", "tokens")
        },
        meeting_readers=meeting_readers(),
        campaign=campaign.budget_report(campaign.DEFAULT_LEDGER),
    )
    campaign.write_json(OUT / "accounting.json", result)
    print(result["iteration"], result["campaign"], result["meeting_readers"])


if __name__ == "__main__":
    main()
