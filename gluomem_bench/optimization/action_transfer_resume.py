"""Resume frozen action ablations after the original sandbox DNS failure."""

import argparse
import json
from decimal import Decimal
from pathlib import Path

from . import action_transfer as trial
from . import campaign, decision_reader, metering

FAILED_RUN = "dec03-transfer-action-v1"
RECOVERY_RUN = "dec03-transfer-action-recovery-v1"
CAP = 320_000
_BASE_MODEL = metering.MeteredModel
FRESH_HASHES = {
    "holdout.json": "e9be89e01d82fdd537253e2395dd0d378c00eeec47a44d836edaf61e0d22dc57",
    "holdout-gold.json": "57f9bc41d255b152a2880a5f064f475641b384804ca23eadf76f0a4005606ba5",
}


class BoundedActionModel(_BASE_MODEL):
    """Use a conservative envelope-sized reservation for already-frozen prompts."""

    def __call__(self, messages, *, max_output_tokens):
        size = len(json.dumps(messages, ensure_ascii=False).encode("utf-8"))
        if size > 16_384:
            raise ValueError("Action reader transcript exceeded metered byte envelope")
        rates = campaign.STUDENT_RATES
        self_copy = _BASE_MODEL.__new__(_BASE_MODEL)
        self_copy.__dict__.update(self.__dict__)
        self_copy.rates = metering.Rates(rates.input, rates.output, 8 * size + 8192)
        return _BASE_MODEL.__call__(
            self_copy, messages, max_output_tokens=max_output_tokens
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("old", "fresh"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    manifest = trial.freeze()
    if decision_reader.read(trial.OUT / "freeze.json") != manifest:
        raise ValueError("Product policy changed after freeze")
    source = trial.OLD if args.phase == "old" else trial.OUT.parent / "fresh"
    if args.phase == "fresh":
        for filename, expected in FRESH_HASHES.items():
            if decision_reader.digest_file(source / filename) != expected:
                raise ValueError("Unexpected fresh corpus or evaluator label hash")
    legacy = campaign.budget_report(campaign.DEFAULT_LEDGER, FAILED_RUN)["run"]["student"]
    reserved = Decimal(str(legacy["pending_usd"])) + Decimal(str(legacy["accounted_usd"]))
    if int(reserved * 1_000_000) + CAP > trial.CAP:
        raise RuntimeError("Recovery plus previous reservations exceeds original branch cap")
    recovery = {
        "candidate_freeze": decision_reader.digest_file(trial.OUT / "freeze.json"),
        "recovery_code_sha256": decision_reader.digest_file(Path(__file__)),
        "previous_run": FAILED_RUN,
        "previous_reservations_usd": str(reserved),
        "recovery_cap_microdollars": CAP,
        "reason": "DNS failed before both original HTTPS connections; reservations retained",
        "fresh_sha256": FRESH_HASHES,
    }
    trial.frozen(trial.OUT / "recovery.json", recovery)
    trial.RUN = RECOVERY_RUN
    trial.CAP = CAP
    # Patch construction at the transport seam only. The frozen prompts and corpus replay are shared.
    original_model = metering.MeteredModel
    metering.MeteredModel = BoundedActionModel
    try:
        trial.evaluate(args.phase, source, manifest | {"recovery": recovery}, offline=args.offline)
    finally:
        metering.MeteredModel = original_model


if __name__ == "__main__":
    main()
