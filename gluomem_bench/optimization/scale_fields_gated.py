"""Apply the archived broad history gate before dispatching the one-call field verifier."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from . import campaign, decision_reader
from . import scale_fields as policy
from . import scale_fields_audit as audit
from . import scale_fields_run as runner
from . import scale_fields_transfer as transfer
from .chrono_reader import sha

ARM = "gated_field_verifier"
NAME = "holdout-gated-verifier"
CAP = 250_000


def archived_calls(path, run, stage, jobs):
    responses = {row["key"]: row for row in decision_reader.read_rows(path)}
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        fees = {
            row[0]: row[1:]
            for row in db.execute(
                "SELECT candidate_hash, calls.id, receipt, elapsed_ms, prompt, completion, actual, "
                "served_model FROM calls JOIN optimization_usage USING(id) "
                "JOIN optimization_receipts USING(id) WHERE run=? AND stage=?",
                (run, stage),
            )
        }
    if (
        responses.keys() != jobs.keys()
        or {hashlib.sha256(key.encode()).hexdigest() for key in jobs} != fees.keys()
        or any(
            not fee[1] or fee[-2] is None or fee[-1] != campaign.STUDENT for fee in fees.values()
        )
    ):
        raise ValueError("Archived jobs, verified provider receipts, and response log differ")
    return responses, {key: fee[:-1] for key, fee in fees.items()}


def make_jobs(asks, packets, router_responses):
    routing, mixed_jobs, chosen_jobs = {}, {}, {}
    for ident, ask in asks.items():
        packet = packets[ident]
        base, mixed = packet["base"], packet["mixed"]
        route_key = sha([ident, base["route"]])
        mode, _ = runner.temporal.validated_route(
            router_responses[route_key]["answer"], base["offers"]
        )
        allow_older = mode == "history" and bool(mixed["witnesses"])
        evidence = packet["evidence"] if allow_older else policy.parse_evidence(base["current"])
        if not allow_older and any(row["status"] != "active" for row in evidence):
            raise ValueError("Unexpected prior evidence in active branch")
        raw_packet = mixed["packet"] if allow_older else base["current"]
        structured = [
            {key: value for key, value in row.items() if key != "source"} for row in evidence
        ]
        structured_bytes = len(
            json.dumps(structured, ensure_ascii=False, separators=(",", ":")).encode()
        )
        if max(len(raw_packet.encode()), structured_bytes) > 4096:
            raise ValueError("Evidence exceeds byte allowance")
        mixed_job = [ident, policy.messages(ask, packet["evidence"], proposal={})]
        chosen_job = [ident, policy.messages(ask, evidence, proposal={})]
        mixed_jobs[sha(mixed_job)] = mixed_job
        chosen_key = sha(chosen_job)
        chosen_jobs[chosen_key] = chosen_job
        routing[ident] = {
            "route_key": route_key,
            "mode": mode,
            "history": allow_older,
            "reader_key": chosen_key,
            "evidence": evidence,
            "evidence_bytes": structured_bytes,
        }
    return chosen_jobs, mixed_jobs, routing


def freeze_inputs(place, original, previous):
    inputs = {
        "primary_dispatch": original / "dispatch.json",
        "control_dispatch": original / "control-dispatch.json",
        "packets": original / "packets.json",
        "router_log": original / "route/responses.jsonl",
        "verify_dispatch": previous / "dispatch.json",
        "verify_log": previous / "reader/responses.jsonl",
        "policy": Path(policy.__file__),
        "runner": Path(runner.__file__),
        "audit": Path(audit.__file__),
    }
    freeze = {
        "role": "post-hoc combination on the previously scored 299-action holdout",
        "rule": "same archived router and broad gate before issuing one-call cited verifier",
        "fallback": "verified active packet only on current, invalid, or no eligible prior",
        "source": decision_reader.digest_file(Path(__file__)),
        "inputs": {name: decision_reader.digest_file(path) for name, path in inputs.items()},
        "model": campaign.STUDENT,
        "max_output": 320,
        "evidence_bytes": 4096,
        "cap_micros": CAP,
    }
    runner.trial.frozen(place / "freeze.json", freeze)
    return freeze


def main():
    original = runner.OUT / "holdout"
    previous = runner.OUT / "holdout-secondary-verify"
    place = runner.OUT / NAME
    place.mkdir(exist_ok=True)
    freeze = freeze_inputs(place, original, previous)
    corpus, asks, labels, _ = runner.read_case_data("holdout", original)
    packets = decision_reader.read(original / "packets.json")
    router_jobs = {
        sha([ident, row["base"]["route"]]): (ident, row["base"]["route"])
        for ident, row in packets.items()
    }
    if sha(router_jobs) != decision_reader.read(original / "control-dispatch.json")["router_jobs"]:
        raise ValueError("Archived router payload hash changed")
    route, router_fees = archived_calls(
        original / "route/responses.jsonl",
        "dec03-scale-fields-holdout-controls-v1",
        "old",
        router_jobs,
    )
    jobs, mixed, routing = make_jobs(asks, packets, route)
    if sha(mixed) != decision_reader.read(previous / "dispatch.json")["jobs"]:
        raise ValueError("Archived one-call verifier payload hash changed")
    historic_raw, historic_fees = archived_calls(
        previous / "reader/responses.jsonl",
        "dec03-scale-fields-holdout-secondary-verify-v1",
        "fresh",
        mixed,
    )
    shared = jobs.keys() & mixed.keys()
    if any(jobs[key] != mixed[key] for key in shared):
        raise ValueError("Reusable payloads must match exactly")
    new = {key: item for key, item in jobs.items() if key not in shared}
    manifest = freeze | {
        "new_jobs": sha(new),
        "reused_jobs": sha(sorted(shared)),
        "routing": sha(routing),
    }
    runner.trial.frozen(place / "dispatch.json", manifest)
    campaign.write_json(
        place / "routing.json",
        {
            ident: {key: value for key, value in entry.items() if key != "evidence"}
            for ident, entry in routing.items()
        },
    )
    runner.CAP[NAME] = CAP
    fresh_raw, fresh_fees = runner.run_stage(place / "reader", NAME, "fresh", new, manifest, 320)

    versions = audit.prior_versions(corpus)
    aliases = audit.correction_map(corpus, packets)
    withdrawals = runner.second.withdrawal_sources(corpus)
    rows = []
    for ident, entry in routing.items():
        packet = packets[ident]
        label, evidence = labels[ident], entry["evidence"]
        key = entry["reader_key"]
        reused = key in shared
        response = (historic_raw if reused else fresh_raw)[key]
        reader = runner.economics(historic_fees if reused else fresh_fees, key)
        router = runner.economics(router_fees, entry["route_key"])
        local_ms = packet["base"]["control_ms"] + packet["base"]["offer_ms"]
        if entry["mode"] == "history":
            local_ms += packet["mixed"]["lookup_ms"]
        candidates = policy.validate(response["answer"], asks[ident], evidence)
        row = runner.grade_candidate(
            ident,
            ARM,
            candidates,
            packet | {"evidence": evidence},
            label,
            [router, reader],
            withdrawals[ident],
        )
        canonical = {
            field: audit.remap(origin, aliases[ident]) for field, origin in row["citations"].items()
        }
        row["scorable_citations"], row["matching_citations"] = transfer.citation_alignment(
            canonical, label
        )
        exposures = sum(
            audit.remap(src["source"], aliases[ident])[0] in withdrawals[ident] for src in evidence
        )
        row.update(
            {
                "canonical_citations": canonical,
                "withheld_exposures": exposures,
                "local_ms": local_ms,
                "reader_ms": reader["ms"],
                "router_ms": router["ms"],
                "pipeline_ms": local_ms + reader["ms"] + router["ms"],
                "reused_calls": 1 + reused,
                "reader_reused": reused,
                "router_mode": entry["mode"],
                "reader_status": response["status"],
                **audit.stale_fields(row["values"], label, versions[ident]),
            }
        )
        rows.append(row)
    campaign.write_json(place / "scores.json", rows)
    controls = decision_reader.read(original / "audited-scores.json")
    mixed_rows = decision_reader.read(previous / "scores.json")
    comparison = (
        rows
        + mixed_rows
        + [row for row in controls if row["arm"] in {"active_control", "gated_any"}]
    )
    summary = runner.report(comparison)
    for arm, result in summary.items():
        for metric in ("older_revision_field_fills", "newer_revision_field_fills"):
            result[metric] = sum(row.get(metric, 0) for row in comparison if row["arm"] == arm)
    eligible = {ident for ident, row in routing.items() if row["history"]}
    local_regex = {
        ident
        for ident, ask in asks.items()
        if runner.temporal.chrono_gluo.HISTORICAL_REQUEST.search(ask["query"])
        and packets[ident]["mixed"]["witnesses"]
    }
    campaign.write_json(
        place / "summary.json",
        {
            "cases": len(asks),
            "new_reader_calls": len(new),
            "reused_reader_calls": len(shared),
            "reused_route_calls": len(route),
            "history_routed_cases": len(eligible),
            "reader_evidence_max_bytes": max(row["evidence_bytes"] for row in routing.values()),
            "local_legacy_regex_equivalence": {
                "history_routes": len(local_regex),
                "matching_decisions": len(asks) - len(eligible ^ local_regex),
            },
            "new_spend": decision_reader.read(place / f"usage-{NAME}.json")["run"]["student"],
            "arms": summary,
        },
    )


if __name__ == "__main__":
    main()
