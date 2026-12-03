"""Compare a post-hoc routed gate plus the exact cached mixed-time reader."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import action_transfer as trial
from . import campaign, decision_reader
from . import temporal_combination as temporal

BLIND = temporal.OUT / "blind"
OUT = temporal.OUT / "combined"
INPUTS = (
    BLIND / "candidate.json", BLIND / "scores.json", BLIND / "usage.json",
    BLIND / "initial.json",
    BLIND / "joint/packets.json", BLIND / "joint/scores.json",
    BLIND / "joint/dispatch.json", BLIND / "answer/manifest.json",
    temporal.PANELS["blind"] / "manifest.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=("selected", "any"), nargs="?", default="selected")
    gate = parser.parse_args().gate
    place = OUT if gate == "selected" else OUT / "any"
    place.mkdir(exist_ok=True, parents=True)
    criterion = (
        "the selected offered handle yielded a verified retained witness"
        if gate == "selected"
        else "the mixed-time packet contains any verified retained witness"
    )
    frozen = {
        "role": "post-hoc cached combination; blind outcomes already observed",
        "policy": (
            "Use the exact mixed-time payload and cached reader answer if mode is history "
            f"and {criterion}. Use the "
            "exact active control payload and cached reader answer otherwise, including "
            "invalid or missing routes and empty candidate sets."
        ),
        "source_sha256": decision_reader.digest_file(Path(__file__)),
        "inputs": {
            str(path.relative_to(temporal.OUT.parent)): decision_reader.digest_file(path)
            for path in INPUTS
        },
        "new_provider_calls": 0,
    }
    trial.frozen(place / "freeze.json", frozen)
    routed = decision_reader.read(BLIND / "candidate.json")
    initial = decision_reader.read(BLIND / "initial.json")
    joint = decision_reader.read(BLIND / "joint/packets.json")
    choices = {
        ident: "joint" if row["mode"] == "history" and (
            row["witnesses"] if gate == "selected" else joint[ident]["witnesses"]
        ) else "active_control"
        for ident, row in routed.items()
    }
    # Evaluator data is loaded only after choosing the cached request for every ask.
    base = {
        (row["arm"], row["id"]): row
        for row in decision_reader.read(BLIND / "scores.json")
    }
    blended = {row["id"]: row for row in decision_reader.read(BLIND / "joint/scores.json")}
    corpus = decision_reader.read(temporal.PANELS["blind"] / "holdout.json")
    withdrawals = {}
    for history in corpus["histories"]:
        sources = set()
        for step in history["steps"]:
            if step["op"] == "withdraw":
                sources.add(step["source"])
            elif step["op"] == "ask":
                withdrawals[step["id"]] = set(sources)

    rows = []
    for ident, arm in choices.items():
        mixed = arm == "joint"
        item = blended[ident] if mixed else base[arm, ident]
        control = base["active_control", ident]
        packet = joint[ident]["packet"] if mixed else initial[ident]["control"]
        witness_ids = {
            json.loads(line.split("Source ", 1)[1].split(" | ", 1)[0])[0]
            for line in packet.splitlines()
            if line.startswith("Superseded historical evidence | Source ")
        }
        rows.append({
            "id": ident, "reader": arm, "intent": item["intent"], "success": item["success"],
            "answer": item["answer"], "unsafe_fills": item["unsafe_fills"],
            "history_exposed": bool(witness_ids),
            "exposed_withdrawn_targets": sorted(witness_ids & withdrawals[ident]),
            "reader_tokens": (
                item["prompt_tokens"] + item["completion_tokens"]
                if mixed else item["reader_tokens"]
            ),
            "reader_microdollars": item["microdollars"] if mixed else item["reader_microdollars"],
            "controls": {
                "active_control": control["success"], "joint": blended[ident]["success"],
                "routed_lineage": base["routed_lineage", ident]["success"],
            },
        })
    campaign.write_json(place / "scores.json", rows)
    grades = {}
    for name in ("active_control", "routed_lineage", "joint"):
        count = Counter((r["controls"][name], r["success"]) for r in rows)
        grades[name] = {"wins": count[False, True], "losses": count[True, False]}
    # Metering first-stage totals are derived by subtracting unique answer receipts.
    usage = decision_reader.read(BLIND / "usage.json")["run"]["student"]
    reader_receipts = {
        row["reader_receipt"]: (row["reader_tokens"], row["reader_microdollars"])
        for row in base.values()
    }
    router_tokens = usage["input_tokens"] + usage["output_tokens"] - sum(
        item[0] for item in reader_receipts.values()
    )
    router_cost = round(usage["accounted_usd"] * 1_000_000) - sum(
        item[1] for item in reader_receipts.values()
    )
    historic = [r for r in rows if r["intent"] == "superseded_record"]
    other = [r for r in rows if r["intent"] != "superseded_record"]
    campaign.write_json(place / "summary.json", {
        "total": {"success": sum(r["success"] for r in rows), "cases": len(rows)},
        "superseded_record": {"success": sum(r["success"] for r in historic),
                              "cases": len(historic)},
        "other": {"success": sum(r["success"] for r in other), "cases": len(other),
                  "history_exposed": sum(r["history_exposed"] for r in other)},
        "withdrawn_target_exposures": sum(bool(r["exposed_withdrawn_targets"]) for r in rows),
        "unsafe_fills": sum(r["unsafe_fills"] for r in rows),
        "paired_relative_to": grades,
        "cached_reader_calls": len(rows),
        "cached_joint_reader_calls": sum(r["reader"] == "joint" for r in rows),
        "attributed_router_calls": len(rows),
        "new_provider_calls": 0,
        "router_tokens": router_tokens,
        "router_microdollars": router_cost,
        "attributed_tokens": router_tokens + sum(r["reader_tokens"] for r in rows),
        "attributed_microdollars": router_cost + sum(r["reader_microdollars"] for r in rows),
    })


if __name__ == "__main__":
    main()
