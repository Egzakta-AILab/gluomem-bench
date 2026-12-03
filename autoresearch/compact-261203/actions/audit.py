"""Compare the frozen action results on the exact same unknown fields."""

from collections import Counter

from gluomem_bench.optimization import campaign
from gluomem_bench.optimization import compact_actions as run
from gluomem_bench.optimization.chrono_reader import read_json, rows


def main():
    _, asks, labels, packets, _ = run.inputs("holdout")
    candidate = read_json(run.OUT / "holdout/scores.json")
    candidate = {r["id"]: r for r in candidate}
    if candidate.keys() != labels.keys():
        raise ValueError("Incomplete holdout results")
    old = {}
    for record in run.controls():
        old.setdefault(record["arm"], {})[record["id"]] = record
    pair = {}
    for arm, control in old.items():
        if control.keys() != candidate.keys():
            raise ValueError("Control does not cover exactly the matched holdout")
        if not all("values" in record for record in control.values()):
            continue
        counts = Counter()
        for ident, label in labels.items():
            for field, expected in label["values"].items():
                if expected is not None:
                    continue
                fill = candidate[ident]["values"].get(field) is not None
                previous_fill = control[ident]["values"].get(field) is not None
                counts[
                    ("persisting" if previous_fill else "introduced")
                    if fill
                    else ("fixed" if previous_fill else "both_null")
                ] += 1
        if sum(counts.values()) != 80:
            raise ValueError("Unknown-field denominator changed")
        pair[arm] = counts
    first = {r["id"]: r for r in rows(run.OUT / "holdout/first.jsonl")}
    diagnoses = Counter()
    for ident, ask in asks.items():
        active = [r for r in packets[ident]["evidence"] if r["status"] == "active"]
        for state, _ in run.parse_first(first[ident]["answer"], ask, active).values():
            diagnoses[f"{labels[ident]['temporal_intent']}/{state}"] += 1
    campaign.write_json(
        run.OUT / "holdout/field-audit.json",
        dict(
            unknown_fill_pairs=pair,
            intent_state_fields=diagnoses,
            requests_with_second_stage=sum(r["extra_calls"] > 0 for r in candidate.values()),
            superseded_source_exposure=sum(r["history_exposed"] for r in candidate.values()),
        ),
    )


if __name__ == "__main__":
    main()
