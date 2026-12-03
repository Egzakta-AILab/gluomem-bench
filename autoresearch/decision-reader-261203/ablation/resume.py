"""Resume frozen jobs under canonical reservations after sandbox DNS failure."""

import argparse
import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor

import run

ORIGINAL_REQUESTS = run.HERE / "requests.jsonl"
FAILED_PRETRANSPORT = run.HERE / "blocked-sandbox-requests.jsonl"
RESUME_MANIFEST = run.HERE / "recovery.json"
RECOVERY_RUN = "dec03-decision-reader-ablation-v1-network-recovery"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dispatch", "score"))
    args = parser.parse_args()
    manifest, trials = run.verify()
    if not RESUME_MANIFEST.exists():
        assert args.command == "dispatch"
        assert not (run.HERE / "receipts.jsonl").exists()
        assert len(run.rows(ORIGINAL_REQUESTS)) == 3
        shutil.move(ORIGINAL_REQUESTS, FAILED_PRETRANSPORT)
        shutil.move(run.HERE / "usage.json", run.HERE / "blocked-sandbox-usage.json")
        run.campaign.write_json(RESUME_MANIFEST, {
            "frozen_design_sha256": manifest["design_sha256"],
            "runner_sha256": hashlib.sha256(run.Path(__file__).read_bytes()).hexdigest(),
            "reason": "Sandbox TCP probe reproduced DNS getaddrinfo failure. First batch had "
                      "two outstanding full-context holds and no provider receipts. The third "
                      "reservation failed locally. Original ledger holds are left in place.",
            "request_roster_unchanged": True,
            "original_ledger_run": run.RUN,
            "retained_unsettled_reservations": 2,
            "ledger_run": RECOVERY_RUN,
            "cap_microdollars": run.CAP,
            "concurrency": 2,
        })
    recovery = run.reader.read(RESUME_MANIFEST)
    assert recovery["runner_sha256"] == hashlib.sha256(run.Path(__file__).read_bytes()).hexdigest()
    run.RUN = RECOVERY_RUN
    run.ThreadPoolExecutor = lambda **_: ThreadPoolExecutor(max_workers=2)
    if args.command == "dispatch":
        run.dispatch(recovery, trials)
    else:
        run.calculate(trials)


if __name__ == "__main__":
    main()
