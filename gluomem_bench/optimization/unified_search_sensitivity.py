"""Recompute the five-family search after provable action V1 schema-key corrections."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from . import campaign, scaled_ada, unified_search
from .chrono_actions import grade
from .unified_search_actions import ARCHIVE, OUTPUT, ROOT, read, rows, sha

PHASES = ("discovery", "validation", "confirmation")


def _correct(row, label):
    """Recover a V1 failure only when all decoded argument values are proved by the receipt."""
    if (
        row["status"] != "scored"
        or not row["valid_schema"]
        or row["correct_slots"] != row["slots"]
        or row["slots"] != len(label["values"])
        or not row["stale_or_withdrawn_output"]
        or row["value"] != 0
    ):
        return False
    terms = [" ".join(term.casefold().split()) for term in label["forbidden"]]
    if not any(term in field.casefold() for term in terms for field in label["values"]):
        return False
    known = json.dumps(label["values"], ensure_ascii=False)
    if not grade(known, label)["success"] or grade(known, label, legacy=True)["success"]:
        return False
    return True


def run(source, destination, python):
    root = ROOT / "autoresearch"
    references = {
        "discovery": root / "chrono-product-261203/train-gold.json",
        "validation": root / "chrono-product-261203/holdout-gold.json",
        "confirmation": unified_search.DEFAULT_FRESH / "holdout-gold.json",
    }
    destination.mkdir(parents=True, exist_ok=True)
    details, files = {}, {}
    with TemporaryDirectory(prefix="five-family-action-v2-") as temporary:
        scratch = Path(temporary)
        for phase in PHASES:
            gold_path = references[phase]
            gold = read(gold_path)
            artifact = source / f"everyday-{phase}.jsonl"
            files[phase] = {"action_receipts": sha(artifact), "action_gold": sha(gold_path)}
            plan = source / f"everyday-{phase}-plan.json"
            if read(plan)["gold_sha256"] != files[phase]["action_gold"]:
                raise ValueError("Sensitivity reference disagrees with the metered action plan")
            copyfile(plan, scratch / plan.name)
            changed, counts = [], Counter()
            with (scratch / artifact.name).open("w", encoding="utf-8") as handle:
                for row in rows(artifact):
                    label = gold[row["example"]]
                    counts["observed_action_receipts"] += 1
                    if _correct(row, label):
                        changed.append({"example": row["example"], "arm": row["arm"]})
                        row["stale_or_withdrawn_output"] = False
                        row["value"] = 1.0
                    elif (
                        label["forbidden"]
                        and row["status"] == "scored"
                        and not (row["valid_schema"] and row["correct_slots"] == row["slots"])
                    ):
                        counts["forbidden_diagnostic_undetermined_without_answer"] += 1
                    print(json.dumps(row, sort_keys=True), file=handle)
            details[phase] = {**counts, "provable_schema_key_corrections": changed}

        original = read(source / "freeze.json")
        seeds = [
            int(method.removeprefix("random_"))
            for method in original["nominees"]
            if method.startswith("random_")
        ]
        settings = (ARCHIVE, "dec03-scaled-outcomes-v1", unified_search.DEFAULT_FRESH)
        unified_search.search(
            scratch, original["method_budget_including_shared_seed"], seeds, python, *settings
        )
        rerun_freeze = read(scratch / "freeze.json")
        copyfile(scratch / "freeze.json", destination / "rerun-freeze.json")
        # Confirmation is a paired scoring sensitivity on the evaluable V1-frozen policies.
        copyfile(source / "freeze.json", scratch / "freeze.json")
        unified_search.confirm(scratch, *settings)
        for name in ("freeze.json", "search-results.json", "confirmation.json"):
            copyfile(scratch / name, destination / name)

    after = read(destination / "confirmation.json")
    before = read(source / "confirmation.json")
    campaign.write_json(
        destination / "sensitivity.json",
        {
            "protocol": "action-v2-provable-schema-metadata-only",
            "hosted_calls": 0,
            "raw_action_answers_available": False,
            "confirmation_reused_v1_frozen_policies": True,
            "search_rerun_same_nominees": rerun_freeze["nominees"] == original["nominees"],
            "search_rerun_selected": rerun_freeze["selected"],
            "v1_artifacts_preserved": True,
            "v1_freeze_sha256": sha(source / "freeze.json"),
            "v1_confirmation_sha256": sha(source / "confirmation.json"),
            "source_fingerprints": files,
            "receipt_audit": details,
            "decision": {
                "v1": {"selected": before["selected"], "promote": before["promote"]},
                "v2_sensitivity": {"selected": after["selected"], "promote": after["promote"]},
            },
            "comparable_confirmation": {
                arm: {
                    name: {
                        "v1": prior[name],
                        "v2_sensitivity": after["reports"][arm][name],
                    }
                    for name in (
                        "macro",
                        "robust",
                        "worst_dataset",
                        "datasets",
                        "action_safety",
                        "gates",
                    )
                }
                for arm, prior in before["reports"].items()
                if arm in after["reports"]
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path, default=OUTPUT / "score-v2-sensitivity")
    parser.add_argument("--ada-python", type=Path, default=scaled_ada.DEFAULT_PYTHON)
    args = parser.parse_args()
    run(args.source, args.out, args.ada_python)
