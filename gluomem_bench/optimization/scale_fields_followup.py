"""Evaluate secondary development-selected action policies on the same holdout."""

import argparse
from pathlib import Path

from . import campaign, scale_fields as policy, scale_fields_audit as audit
from . import scale_fields_run as runner, scale_fields_safety as safety
from . import scale_fields_transfer as transfer
from .chrono_reader import sha

CAPS = {"verify": 260_000, "safety": 200_000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=CAPS)
    args = parser.parse_args()
    variant = args.variant
    original = runner.OUT / "holdout"
    place = runner.OUT / f"holdout-secondary-{variant}"
    place.mkdir(exist_ok=True)
    dev = runner.OUT / ("dev-ablation" if variant == "verify" else "dev-safety")
    freeze = {
        "role": "secondary arm after development analysis; frozen without reading primary holdout grades",
        "source": runner.decision_reader.digest_file(Path(__file__)),
        "policy_source": runner.decision_reader.digest_file(Path(policy.__file__)),
        "safety_source": runner.decision_reader.digest_file(Path(safety.__file__)),
        "development_policy": runner.decision_reader.digest_file(dev / "freeze.json"),
        "development_results": runner.decision_reader.digest_file(dev / "summary.json"),
        "primary_dispatch": runner.decision_reader.digest_file(original / "dispatch.json"),
        "model": campaign.STUDENT, "microdollars_cap": CAPS[variant],
    }
    runner.trial.frozen(place / "freeze.json", freeze)
    corpus, asks, labels, _ = runner.read_case_data("holdout", original)
    packets = runner.decision_reader.read(original / "packets.json")
    withdrawals = runner.second.withdrawal_sources(corpus)
    aliases = audit.correction_map(corpus, packets)
    versions = audit.prior_versions(corpus)
    if variant == "safety":
        draft = safety.read_pass(original / "draft", asks, packets)
        repair = safety.read_pass(original / "check", asks, packets)
    jobs, keys, disputes = {}, {}, {}
    for ident, ask in asks.items():
        evidence = packets[ident]["evidence"]
        if variant == "verify":
            payload = policy.messages(ask, evidence, proposal={})
        else:
            disputed, payload = safety.job(ask, evidence, draft[ident], repair[ident])
            if not disputed:
                continue
            disputes[ident] = disputed
        key = sha([ident, payload])
        jobs[key], keys[ident] = (ident, payload), key
    runner.trial.frozen(place / "dispatch.json", freeze | {"jobs": sha(jobs)})
    name = f"holdout-secondary-{variant}"
    runner.CAP[name] = CAPS[variant]
    raw, fees = runner.run_stage(place / "reader", name, "fresh", jobs, freeze | {"jobs": sha(jobs)},
                                 320 if variant == "verify" else 192)
    previous = runner.decision_reader.read(original / "audited-scores.json")
    old = {row["id"]: row for row in previous if row["arm"] == "repair"}
    rows = []
    arms = ("verify_alone",) if variant == "verify" else ("review_disagreement", "review_and_subject")
    for arm in arms:
        for ident, ask in asks.items():
            item, packet = labels[ident], packets[ident]
            evidence = packet["evidence"]
            key = keys.get(ident)
            steps = [runner.economics(fees, key)] if key else []
            if variant == "verify":
                candidates = policy.validate(raw[key]["answer"], ask, evidence)
            else:
                _, votes = policy.parse_answer(raw[key]["answer"]) if key else (None, {})
                if not isinstance(votes, dict) or votes.keys() != disputes.get(ident, {}).keys():
                    votes = {}
                candidates = safety.choose(draft[ident], repair[ident], votes, ask, evidence,
                                           anchor=arm == "review_and_subject")
            row = runner.grade_candidate(ident, arm, candidates, packet, item, steps, withdrawals[ident])
            canonical = {field: audit.remap(origin, aliases[ident]) for field, origin in row["citations"].items()}
            row["scorable_citations"], row["matching_citations"] = transfer.citation_alignment(canonical, item)
            row["canonical_citations"] = canonical
            row["withheld_exposures"] = sum(audit.remap(src["source"], aliases[ident])[0] in withdrawals[ident]
                                           for src in evidence)
            row.update(audit.stale_fields(row["values"], item, versions[ident]))
            if variant == "safety":
                earlier = old[ident]
                row.update({
                    "tokens": row["tokens"] + earlier["tokens"],
                    "microdollars": row["microdollars"] + earlier["microdollars"],
                    "pipeline_ms": row["pipeline_ms"] + earlier["pipeline_ms"] - row["local_ms"],
                    "receipts": earlier["receipts"] + row["receipts"], "reused_calls": 2,
                })
            rows.append(row)
    campaign.write_json(place / "scores.json", rows)
    summary = runner.report(previous + rows)
    for arm in summary:
        subset = [row for row in previous + rows if row["arm"] == arm]
        nulls = summary[arm]["correct_unknowns"] + summary[arm]["false_abstentions"]
        summary[arm].update({
            "null_precision": summary[arm]["correct_unknowns"] / max(1, nulls),
            "null_recall": summary[arm]["correct_unknowns"] / summary[arm]["unknown_slots"],
            "older_revision_field_fills": sum(row.get("older_revision_field_fills", 0) for row in subset),
            "newer_revision_field_fills": sum(row.get("newer_revision_field_fills", 0) for row in subset),
        })
    campaign.write_json(place / "summary.json", {"new_call_inputs": len(jobs), "arms": summary})


if __name__ == "__main__":
    main()
