"""Score prospective field citations against per-field event/revision labels."""

from pathlib import Path

from . import action_transfer as trial
from . import decision_reader, scale_fields_run as runner


def citation_alignment(citations, label):
    field_witnesses = label.get("field_witness_revisions", {})
    action_witnesses = label.get("witness_revisions", {})
    scorable, matching = 0, 0
    for field, origin in citations.items():
        expected = field_witnesses.get(field, action_witnesses)
        if field not in field_witnesses and not expected and origin != "request":
            continue
        scorable += 1
        if label["values"].get(field) is None:
            continue
        if origin == "request":
            matching += (field in field_witnesses and not expected or (
                field not in field_witnesses and label["temporal_intent"] == "current_instruction"
            ))
        else:
            matching += expected.get(origin[0]) == origin[1]
    return scorable, matching


def main():
    # Bind the evaluator and the completed selection before the runner opens the holdout.
    place = runner.OUT / "holdout"
    selection = runner.OUT / "dev/selection.json"
    trial.frozen(place / "evaluation-freeze.json", {
        "source": decision_reader.digest_file(Path(__file__)),
        "development_selection": decision_reader.digest_file(selection),
        "authorization": decision_reader.digest_file(place / "authorized-fixture.json"),
        "citation_metric": "per-field expected event/revision or explicit request authority",
    })
    original = runner.grade_candidate

    def evaluate(ident, arm, candidates, packet, label, steps, withdrawals):
        row = original(ident, arm, candidates, packet, label, steps, withdrawals)
        row["scorable_citations"], row["matching_citations"] = citation_alignment(row["citations"], label)
        return row

    runner.grade_candidate = evaluate
    try:
        runner.main()
    finally:
        runner.grade_candidate = original


if __name__ == "__main__":
    main()
