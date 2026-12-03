"""Reconcile verified pre-dispatch DNS failures and resume the frozen run."""
import argparse
import socket
from collections import defaultdict
from contextlib import closing

import carry
from gluomem_bench.optimization.scaled_campaign_report import _meter_rows

ATTEMPT = carry.OUT / "fresh-receipts.jsonl"
VOID = carry.OUT / "pre-dispatch-receipts.jsonl"
OLD_RESULTS = carry.OUT / "pre-dispatch-results.json"


def indexed_meter(run, *, include_dns=False):
    by_request = defaultdict(list)
    for row in _meter_rows(carry.campaign.DEFAULT_LEDGER, (run,)):
        if row["status"] == "pre_dispatch_dns_failure" and not include_dns:
            continue
        ident = row["case_id"].rsplit("/", 1)[-1]
        arm = row["stage"].removeprefix("unified.answer.")
        by_request[ident, arm].append(row)
    return by_request


def reconcile(reg):
    if VOID.exists():
        return
    original = carry.rows(ATTEMPT)
    expected = {(r["example"], r["arm"]): r["status"] for r in original}
    assert len(expected) == 168
    assert set(expected.values()) == {"gaierror", "RuntimeError"}
    original_meter = indexed_meter(reg["ledger_run"], include_dns=True)
    assert original_meter.keys() == {k for k, v in expected.items() if v == "gaierror"}
    ledger = carry.open_ledger(reg["fingerprint"], run=reg["ledger_run"], cap=carry.CAP)
    with closing(ledger.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        records = db.execute(
            """SELECT u.id, u.case_id, u.stage, u.status, c.actual,
                      c.prompt, c.completion, r.id
                 FROM optimization_usage u
                 JOIN calls c USING (id)
                 LEFT JOIN optimization_receipts r USING (id)
                 WHERE u.run=?""",
            (reg["ledger_run"],),
        ).fetchall()
        assert len(records) == len(original_meter) == 101
        for ident, case, stage, status, actual, prompt, completion, receipt in records:
            arm = stage.removeprefix("unified.answer.")
            assert expected[case.rsplit("/", 1)[-1], arm] == "gaierror"
            assert (
                status == "pending" and actual is None
                or status == "pre_dispatch_dns_failure" and actual == 0
            )
            assert prompt is None and completion is None and receipt is None
            db.execute("UPDATE calls SET actual=0 WHERE id=?", (ident,))
            db.execute(
                """UPDATE optimization_usage SET status='pre_dispatch_dns_failure',
                          accounting='no_request' WHERE id=?""",
                (ident,),
            )
    ATTEMPT.rename(VOID)
    old_results = carry.OUT / "results.json"
    if old_results.exists():
        old_results.replace(OLD_RESULTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "report"))
    args = parser.parse_args()
    reg, plan, requests = carry.build_plan()
    if args.phase == "collect":
        socket.getaddrinfo("openrouter.ai", 443)
        reconcile(reg)

    carry.meter_rows = indexed_meter
    if args.phase == "collect":
        carry.collect(reg, plan, requests)
    else:
        carry.report(reg, plan)


if __name__ == "__main__":
    main()

