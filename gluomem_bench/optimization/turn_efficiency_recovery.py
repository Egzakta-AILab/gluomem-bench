"""Retry one settled technical failure on a frozen efficiency request."""

import argparse
import hashlib
from collections import Counter, defaultdict

from . import campaign
from . import turn_efficiency as trial
from .chrono_reader import read_json, rows, sha
from .scaled_campaign_report import _meter_rows


def recover(phase):
    lock = read_json(trial.OUT / "freeze.json")
    if lock["protocol_hash"] != sha(trial.protocol()):
        raise ValueError("Recovery requires the frozen request policy")
    output = trial.OUT / phase / "grades.jsonl"
    recorded = rows(output)
    attempts = Counter(r["request"] for r in recorded)
    receipts = defaultdict(list)
    for row in _meter_rows(campaign.DEFAULT_LEDGER, (trial.RUN,)):
        if row["case_id"].startswith(phase + "/"):
            receipts[row["candidate_hash"]].append(row)
    eligible = set()
    for row in recorded:
        sig = row["request"]
        if attempts[sig] != 1 or row["status"] not in {"reader_failed", "grading_failed"}:
            continue
        charges = receipts[hashlib.sha256(sig.encode()).hexdigest()]
        if charges and all(r["actual"] is not None for r in charges):
            eligible.add(sig)
    print(f"{phase}: {len(eligible)} settled technical failures eligible for one retry", flush=True)
    if not eligible:
        return

    def selected_rows(path):
        values = rows(path)
        if path == output:
            return [r for r in values if r["request"] not in eligible]
        return values

    jobs, labels, plan = trial.build(phase)
    original = trial.rows
    trial.rows = selected_rows
    try:
        trial.acquire(phase, jobs, labels, plan)
    finally:
        trial.rows = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validation", "confirmation"))
    recover(parser.parse_args().phase)
