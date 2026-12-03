"""Run the frozen action arms on a separately hashed temporal stress panel."""

import argparse
from decimal import Decimal
from pathlib import Path

from . import action_transfer as trial
from . import action_transfer_resume as resume
from . import campaign, decision_reader, metering

RUN = "dec03-transfer-action-stress-v1"
CAP = 300_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("manifest_sha256")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    manifest = trial.freeze()
    if decision_reader.read(trial.OUT / "freeze.json") != manifest:
        raise ValueError("Product policy changed after freeze")
    fixture = args.fixture.resolve()
    fixture.relative_to(trial.OUT.parent)
    fixture_manifest = fixture / "manifest.json"
    if decision_reader.digest_file(fixture_manifest) != args.manifest_sha256:
        raise ValueError("Stress panel provenance manifest changed")
    for filename in ("holdout.json", "holdout-gold.json"):
        expected = decision_reader.read(fixture_manifest)["sha256"][filename]
        if decision_reader.digest_file(fixture / filename) != expected:
            raise ValueError("Stress panel corpus or evaluator labels changed")
    total = Decimal(0)
    for run in (resume.FAILED_RUN, resume.RECOVERY_RUN):
        student = campaign.budget_report(campaign.DEFAULT_LEDGER, run)["run"]["student"]
        total += Decimal(str(student["accounted_usd"])) + Decimal(str(student["pending_usd"]))
        if run == resume.RECOVERY_RUN and (
            student["requests"] != 301 or student["pending_usd"] != 0
        ):
            raise ValueError("Primary synthetic measurements must be fully settled")
    if int(total * 1_000_000) + CAP > trial.CAP:
        raise ValueError("Stress cap would exceed the original branch budget including held calls")

    study = {
        "candidate_freeze_sha256": decision_reader.digest_file(trial.OUT / "freeze.json"),
        "fixture_manifest_sha256": args.manifest_sha256,
        "prior_action_accounted_and_held_usd": str(total),
        "stress_cap_microdollars": CAP,
        "execution_sha256": decision_reader.digest_file(Path(__file__)),
        "selection_role": "targeted diagnostic, following primary transfer measurements",
    }
    trial.OUT = trial.OUT / "stress"
    trial.OUT.mkdir(exist_ok=True)
    trial.frozen(trial.OUT / "manifest.json", study)
    trial.RUN = RUN
    trial.CAP = CAP
    original_model = metering.MeteredModel
    metering.MeteredModel = resume.BoundedActionModel
    try:
        trial.evaluate("fresh", fixture, manifest | {"stress": study}, offline=args.offline)
    finally:
        metering.MeteredModel = original_model


if __name__ == "__main__":
    main()
