"""Post-selection development ablation of draft visibility and literal binding."""

from pathlib import Path

from . import campaign, scale_fields as policy, scale_fields_run as runner
from . import scale_fields_transfer as transfer
from .chrono_reader import sha


def main():
    original = runner.OUT / "dev"
    place = runner.OUT / "dev-ablation"
    place.mkdir(exist_ok=True)
    freeze = {
        "role": "exploratory after selection; never used to choose the transfer arm",
        "implementation": runner.decision_reader.digest_file(Path(__file__)),
        "selection": runner.decision_reader.digest_file(original / "selection.json"),
        "development_dispatch": runner.decision_reader.digest_file(original / "dispatch.json"),
        "model": campaign.STUDENT,
        "microdollars_cap": 100_000,
    }
    corpus, asks, labels, _ = runner.read_case_data("dev", original)
    packets = runner.decision_reader.read(original / "packets.json")
    withdrawals = runner.second.withdrawal_sources(corpus)
    jobs = {}
    for ident, ask in asks.items():
        payload = policy.messages(ask, packets[ident]["evidence"], proposal={})
        jobs[sha([ident, payload])] = ident, payload
    freeze["jobs"] = sha(jobs)
    runner.trial.frozen(place / "freeze.json", freeze)
    runner.CAP["dev-ablation"] = freeze["microdollars_cap"]
    raw, fees = runner.run_stage(place / "verify-alone", "dev-ablation", "fresh", jobs, freeze, 320)
    rows = runner.decision_reader.read(original / "field-scores.json")
    for literal in (True, False):
        for key, (ident, _) in jobs.items():
            packet = packets[ident]
            candidates = policy.validate(raw[key]["answer"], asks[ident], packet["evidence"], literal=literal)
            row = runner.grade_candidate(
                ident, "verify_alone" if literal else "verify_alone_no_literal_gate", candidates,
                packet, labels[ident], [runner.economics(fees, key)], withdrawals[ident],
            )
            rows.append(row)
    for row in rows:
        row["scorable_citations"], row["matching_citations"] = transfer.citation_alignment(
            row["citations"], labels[row["id"]],
        )
    campaign.write_json(place / "scores.json", rows)
    campaign.write_json(place / "summary.json", runner.report(rows))


if __name__ == "__main__":
    main()
