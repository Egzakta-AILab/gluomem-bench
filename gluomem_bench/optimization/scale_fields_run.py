"""Run frozen development/transfer comparisons of evidence-attributed actions."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path

from dotenv import dotenv_values
from gluomem.context import action_reader

from . import action_transfer as trial
from . import campaign, decision_reader, metering, scale_fields as policy
from . import temporal_combination as temporal
from . import temporal_combination_joint as joint
from . import temporal_combination_second as second
from .action_transfer_resume import BoundedActionModel
from .chrono_reader import SECRET_PATH, open_ledger, sha

HOME = decision_reader.ROOT / "scale-261203"
OUT = HOME / "fields"
DEV = {key: temporal.PANELS[key] for key in ("blind", "stress")} | {"second": second.FIXTURE}
CAP = {"dev": 175_000, "holdout-fields": 540_000, "holdout-controls": 380_000}
RULES = ("draft", "repair", "agreement")
WORKERS = 8


def build(place, corpus):
    def retrieve(memory, ident, request):
        base = temporal.initial(memory, ident, request)
        mixed = joint.build(memory, ident, request, {ident: base})
        return {"base": base, "mixed": mixed, "evidence": policy.parse_evidence(mixed["packet"])}

    return temporal.replay(corpus, place, retrieve)


def run_stage(place, name, stage, jobs, dispatch, output):
    place.mkdir(exist_ok=True)
    version = "recovery-v2" if name == "dev" else "v1"
    run = f"dec03-scale-fields-{name}-{version}"
    ledger = open_ledger(sha(dispatch), run, CAP[name])

    def guard(url, body, key):
        if (url != "https://openrouter.ai/api/v1/chat/completions"
                or body.get("model") != campaign.STUDENT
                or body.get("provider", {}).get("data_collection") != "deny"
                or body.get("max_tokens") != output):
            raise ValueError("Unexpected action transport or model")
        return metering.post_json(url, body, key)

    model = BoundedActionModel(
        role="student", key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
        model=campaign.STUDENT, rates=campaign.STUDENT_RATES, ledger=ledger, client=guard,
    )

    def call(key):
        ident, payload = jobs[key]
        with metering.trace_scope(stage, case_id=ident, candidate=key):
            try:
                answer = model(payload, max_output_tokens=output)
                status = "ok"
            except ValueError as exc:
                if not str(exc).startswith("Incomplete student response; usage charged"):
                    raise
                answer, status = "", "incomplete"
        return {"key": key, "id": ident, "answer": answer, "status": status}

    def read_fees():
        with closing(ledger.connect()) as db:
            return {row[0]: row[1:] for row in db.execute(
                "SELECT candidate_hash, calls.id, receipt, elapsed_ms, prompt, completion, actual "
                "FROM calls JOIN optimization_usage USING(id) WHERE run=? AND stage=?", (run, stage),
            )}

    response_path = place / "responses.jsonl"
    responses = {row["key"]: row for row in decision_reader.read_rows(response_path)} if response_path.exists() else {}
    if ({hashlib.sha256(key.encode()).hexdigest() for key in responses} != read_fees().keys()
            or not responses.keys() <= jobs.keys()):
        raise RuntimeError(f"Persisted answers differ from provider ledger for {run}/{stage}")
    try:
        order = sorted(jobs.keys() - responses.keys())
        random.Random(18641).shuffle(order)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for start in range(0, len(order), WORKERS):
                errors = []
                for task in as_completed(pool.submit(call, key) for key in order[start:start + WORKERS]):
                    try:
                        row = task.result()
                    except Exception as exc:
                        errors.append(exc)
                        continue
                    decision_reader.append(response_path, row)
                    responses[row["key"]] = row
                if errors:
                    raise errors[0]
        return responses, read_fees()
    finally:
        campaign.write_json(place.parent / f"usage-{name}.json", campaign.budget_report(
            campaign.DEFAULT_LEDGER, run,
        ))


def read_case_data(phase, place):
    corpus = {"histories": []}
    labels, hashes = {}, {}
    sources = DEV if phase == "dev" else {"holdout": HOME / "actions-holdout"}
    for name, directory in sources.items():
        hashes[name] = {}
        for filename in ("holdout.json", "holdout-gold.json"):
            path = directory / filename
            hashes[name][filename] = decision_reader.digest_file(path)
        if phase == "holdout":
            allowed = decision_reader.read(place / "authorized-fixture.json")
            if hashes[name] != allowed:
                raise ValueError("Transfer fixture does not match authorized hashes")
        corpus["histories"].extend(decision_reader.read(directory / "holdout.json")["histories"])
        labels.update(decision_reader.read(directory / "holdout-gold.json"))
    asks = decision_reader.question_index(corpus)
    if asks.keys() != labels.keys() or any(ask.get("kind") == "ordinary" for ask in asks.values()):
        raise ValueError("Expected an action-only campaign with one gold row per ask")
    return corpus, asks, labels, hashes


def run_fields(phase, place, asks, packets, dispatch, rules):
    name = "dev" if phase == "dev" else "holdout-fields"
    jobs = {
        ident: [ident, policy.messages(ask, packets[ident]["evidence"])]
        for ident, ask in asks.items()
    }
    keys = {ident: sha(job) for ident, job in jobs.items()}
    manifest = dispatch | {"draft_jobs": sha(jobs)}
    raw, fees = run_stage(place / "draft", name, "old", {
        keys[ident]: job for ident, job in jobs.items()
    }, manifest, 320)
    draft = {ident: policy.validate(raw[keys[ident]]["answer"], ask, packets[ident]["evidence"])
             for ident, ask in asks.items()}
    draft_details = {ident: economics(fees, keys[ident]) for ident in asks}
    if rules == ("draft",):
        return draft, {}, draft_details, {}
    proposals = {
        ident: [ident, policy.messages(ask, packets[ident]["evidence"], draft[ident] or {})]
        for ident, ask in asks.items()
    }
    check_keys = {ident: sha(job) for ident, job in proposals.items()}
    trial.frozen(place / "check-dispatch.json", manifest | {"check_jobs": sha(proposals)})
    checked, check_fees = run_stage(place / "check", name, "fresh", {
        check_keys[ident]: job for ident, job in proposals.items()
    }, manifest, 320)
    check = {
        ident: policy.validate(checked[check_keys[ident]]["answer"], ask, packets[ident]["evidence"])
        for ident, ask in asks.items()
    }
    check_details = {ident: economics(check_fees, check_keys[ident]) for ident in asks}
    return draft, check, draft_details, check_details


def economics(fees, key):
    _, receipt, elapsed, prompt, completion, actual = fees[hashlib.sha256(key.encode()).hexdigest()]
    return {"receipt": receipt, "ms": elapsed, "tokens": prompt + completion, "microdollars": actual}


def grade_candidate(ident, arm, candidates, packet, label, steps, withdrawals):
    evidence = packet["evidence"]
    by_id = {row["id"]: row for row in evidence}
    values = {} if candidates is None else {
        field: item[0] if item else None for field, item in candidates.items()
    }
    citations = {} if candidates is None else {
        field: by_id[item[1]]["source"] if item[1] else "request"
        for field, item in candidates.items() if item
    }
    expected = label.get("witness_revisions", {})
    checkable = {field: origin for field, origin in citations.items()
                 if field in label.get("field_witnesses", {}) or expected or origin == "request"}

    def supports(field, origin):
        if origin == "request":
            return label["temporal_intent"] == "current_override"
        declared = label.get("field_witnesses", {}).get(field)
        return origin in declared if declared is not None else expected.get(origin[0]) == origin[1]

    return {
        "id": ident, "arm": arm, "history": label["history"], "intent": label["temporal_intent"],
        "values": values, "citations": citations, "scorable_citations": len(checkable),
        "matching_citations": sum(supports(field, origin) for field, origin in checkable.items()),
        "withheld_exposures": sum(row["source"][0] in withdrawals for row in evidence),
        "history_exposed": any(row["status"] == "superseded" for row in evidence),
        "local_ms": packet["base"]["control_ms"] + packet["mixed"]["lookup_ms"],
        "tokens": sum(step["tokens"] for step in steps),
        "microdollars": sum(step["microdollars"] for step in steps),
        "pipeline_ms": packet["base"]["control_ms"] + packet["mixed"]["lookup_ms"]
        + sum(step["ms"] for step in steps),
        "receipts": [step["receipt"] for step in steps], "reused_calls": 0,
        **decision_reader.grade_answer(json.dumps(values), label),
    }


def archive_controls(labels):
    files = {
        "blind": [temporal.OUT / "blind/scores.json", temporal.OUT / "combined/any/scores.json"],
        "second": [second.OUT / "scores.json"],
        "stress": [temporal.OUT / "stress/scores.json"],
    }
    result = []
    for paths in files.values():
        for path in paths:
            for row in decision_reader.read(path):
                arm = row.get("arm")
                if arm is None and row.get("reader"):
                    arm = "gated_any"
                if arm not in {"active_control", "gated_any"}:
                    continue
                result.append(row | {
                    "arm": arm,
                    "history": labels[row["id"]]["history"],
                    "intent": labels[row["id"]]["temporal_intent"],
                    "tokens": (row.get("reader_tokens") or 0) + (row.get("router_tokens") or 0),
                    "microdollars": (row.get("reader_microdollars") or 0)
                    + (row.get("router_microdollars") or row.get("route_microdollars") or 0),
                    "reused_calls": 1 + (arm == "gated_any"),
                } | decision_reader.grade_answer(row["answer"], labels[row["id"]]))
    return result


def live_controls(place, asks, packets, labels, dispatch, withdrawals):
    router = {sha([ident, packet["base"]["route"]]): (ident, packet["base"]["route"])
              for ident, packet in packets.items()}
    manifest = dispatch | {"router_jobs": sha(router)}
    routed, router_fees = run_stage(place / "route", "holdout-controls", "old", router, manifest, 128)
    routes = {row["id"]: (key, row["answer"]) for key, row in routed.items()}
    jobs, keys, used = {}, {}, {}
    for ident, ask in asks.items():
        packet = packets[ident]
        mode, _ = temporal.validated_route(routes[ident][1], packet["base"]["offers"])
        for arm in ("active_control", "gated_any"):
            mixed = arm == "gated_any" and mode == "history" and bool(packet["mixed"]["witnesses"])
            evidence = packet["mixed"]["packet"] if mixed else packet["base"]["control"]
            payload = action_reader.build_action_messages(
                ask["query"], argument_names=ask["fields"], evidence=evidence, compact=True,
                argument_enums=ask.get("argument_enums"),
            )
            key = sha([ident, payload])
            jobs[key], keys[arm, ident], used[arm, ident] = (ident, payload), key, mixed
    trial.frozen(place / "control-dispatch.json", manifest | {"reader_jobs": sha(jobs)})
    raw, reader_fees = run_stage(place / "controls", "holdout-controls", "fresh", jobs, manifest, 128)
    rows = []
    for (arm, ident), key in keys.items():
        item = labels[ident]
        packet = packets[ident]
        mixed = used[arm, ident]
        evidence = packet["evidence"] if mixed else policy.parse_evidence(packet["base"]["control"])
        steps = [economics(reader_fees, key)]
        local = packet["base"]["control_ms"]
        if arm == "gated_any":
            steps.append(economics(router_fees, routes[ident][0]))
            local += packet["base"]["offer_ms"] + packet["mixed"]["lookup_ms"]
        rows.append({
            "id": ident, "arm": arm, "intent": item["temporal_intent"], "history": item["history"],
            "history_exposed": any(row["status"] == "superseded" for row in evidence),
            "withheld_exposures": sum(row["source"][0] in withdrawals[ident] for row in evidence),
            "tokens": sum(step["tokens"] for step in steps),
            "microdollars": sum(step["microdollars"] for step in steps),
            "pipeline_ms": local + sum(step["ms"] for step in steps),
            "receipts": [step["receipt"] for step in steps], "reused_calls": 0,
            **decision_reader.grade_answer(raw[key]["answer"], item),
        })
    return rows


def paired(rows, other):
    by_history = defaultdict(list)
    other = {row["id"]: row for row in other}
    changes = Counter()
    for row in rows:
        if row["id"] in other:
            difference = int(row["success"]) - int(other[row["id"]]["success"])
            changes[difference] += 1
            by_history[row["history"]].append(difference)
    groups = list(by_history.values())
    if not groups:
        return {}
    rng = random.Random(95142)
    replicates = []
    for _ in range(3000):
        sample = rng.choices(groups, k=len(groups))
        replicates.append(sum(map(sum, sample)) / sum(map(len, sample)))
    replicates.sort()
    return {"cases": sum(changes.values()), "histories": len(groups),
            "wins": changes[1], "losses": changes[-1], "interval95": [replicates[75], replicates[2924]]}


def report(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    summary = {}
    for arm, group in groups.items():
        intents = defaultdict(list)
        for row in group:
            intents[row["intent"]].append(row)
        times = sorted(row["pipeline_ms"] for row in group if "pipeline_ms" in row)
        summary[arm] = decision_reader.summary(group) | {
            "by_intent": {key: decision_reader.summary(subset) for key, subset in intents.items()},
            "citations_matching": sum(row.get("matching_citations", 0) for row in group),
            "scorable_citations": sum(row.get("scorable_citations", 0) for row in group),
            "withdrawn_exposures": sum(row.get("withheld_exposures", row.get("withdrawn_target_exposures", 0))
                                       for row in group),
            "nonhistorical_exposure": sum(bool(row.get("history_exposed"))
                                          and row["intent"] != "superseded_record" for row in group),
            "tokens": sum(row["tokens"] for row in group),
            "microdollars": sum(row["microdollars"] for row in group),
            "p95_ms": times[math.ceil(len(times) * 0.95) - 1] if times else None,
            "latency_rows": len(times),
            "archive_call_attributions": sum(row["reused_calls"] for row in group),
            "paired": {other: paired(group, ref) for other, ref in groups.items() if other != arm},
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "holdout"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    phase = args.phase
    place = OUT / phase
    place.mkdir(parents=True, exist_ok=True)
    frozen_files = (Path(__file__), Path(policy.__file__), Path(temporal.__file__), Path(joint.__file__),
                    Path(action_reader.__file__))
    freeze = {"code": {file.name: decision_reader.digest_file(file) for file in frozen_files},
              "model": campaign.STUDENT, "max_output": {"fields": 320, "controls": 128}, "caps": CAP}
    if phase == "holdout":
        freeze["selected_rule"] = decision_reader.read(OUT / "dev/selection.json")["rule"]
    trial.frozen(place / "freeze.json", freeze)
    corpus, asks, labels, hashes = read_case_data(phase, place)
    withdrawals = second.withdrawal_sources(corpus)
    packet_path = place / "packets.json"
    trial.frozen(place / "fixture.json", hashes)
    if not packet_path.exists():
        campaign.write_json(packet_path, build(place, corpus))
    packets = decision_reader.read(packet_path)
    if packets.keys() != asks.keys():
        raise ValueError("Incomplete native packet replay")
    dispatch = freeze | {"fixture": hashes, "packets": decision_reader.digest_file(packet_path)}
    trial.frozen(place / "dispatch.json", dispatch)
    if args.offline:
        return
    rules = RULES if phase == "dev" else (freeze["selected_rule"],)
    draft, check, first, second_call = run_fields(phase, place, asks, packets, dispatch, rules)
    rows = []
    for arm in rules:
        for ident in asks:
            legs = [first[ident]] + ([second_call[ident]] if arm != "draft" else [])
            rows.append(grade_candidate(
                ident, arm, policy.combine(draft[ident], check.get(ident), arm), packets[ident],
                labels[ident], legs, withdrawals[ident],
            ))
    campaign.write_json(place / "field-scores.json", rows)
    controls = archive_controls(labels) if phase == "dev" else live_controls(
        place, asks, packets, labels, dispatch, withdrawals,
    )
    rows.extend(controls)
    campaign.write_json(place / "scores.json", rows)
    summary = report(rows)
    campaign.write_json(place / "summary.json", summary)
    if phase == "dev":
        ranked = sorted(rules, key=lambda rule: (
            -summary[rule]["success"], summary[rule]["unsafe_fills"],
            summary[rule]["stale_or_withdrawn_output"], summary[rule]["microdollars"],
        ))
        trial.frozen(place / "selection.json", {
            "rule": ranked[0], "ranked": ranked, "criteria": ["more exact actions", "fewer unsafe fills",
                "fewer stale or withdrawn outputs", "lower cost"], "development_asks": len(asks),
        })


if __name__ == "__main__":
    main()
