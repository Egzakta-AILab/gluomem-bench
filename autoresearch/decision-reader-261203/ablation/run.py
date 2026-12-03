"""Freeze, dispatch, and score two isolated ablations on the incumbent reader."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from dotenv import dotenv_values

from gluomem_bench.optimization import campaign, decision_reader as reader, metering
from gluomem_bench.optimization.chrono_reader import open_ledger, rows, sha
from gluomem_bench.optimization.field_trial import RUN as ARCHIVED_RUN

HERE = Path(__file__).resolve().parent
RUN = "dec03-decision-reader-ablation-v1"
CAP = 900_000
STAGE = "isolated-ablation"
SENTENCE = "Use the exact stored value when known. "
DIRECTORIES = {"regression": reader.REGRESSION, "fresh": reader.FRESH}


def stable_source(item):
    return item["id"], item["time"], item["raw"]


def merge(original, additional):
    packet = original["text"]
    original_lines = set(packet.splitlines(keepends=True))
    seen = {stable_source(line) for line in original["evidence"]
            if line["text"] + "\n" in original_lines}
    appended = 0
    for item in additional["evidence"]:
        line = item["text"] + "\n"
        source = stable_source(item)
        if not item["verified"] or line in original_lines or source in seen:
            continue
        if len((packet + line).encode("utf-8")) <= 4096:
            packet += line
            seen.add(source)
            original_lines.add(line)
            appended += 1
    return packet, appended


def design():
    trials = []
    for split, directory in DIRECTORIES.items():
        asks = reader.question_index(reader.read(directory / "holdout.json"))
        base_packets = reader.packets_for(directory / "source-first/packets.jsonl", asks)
        additional = (reader.packets_for(directory / "second-native.jsonl", asks)
                      if split == "fresh" else {})
        for case, step in asks.items():
            original = base_packets[case]
            baseline = reader.payload_for(step, original["text"], reader.BASE)
            assert baseline[0]["content"].count(SENTENCE) == 1
            ablated = [dict(message) for message in baseline]
            ablated[0]["content"] = ablated[0]["content"].replace(SENTENCE, "", 1)
            common = dict(id=case, split=split, kind=step.get("kind", "action"),
                          lookup_ms=original["latency_ms"], routed=False, lines_added=0)
            trials.extend([
                dict(common, arm="incumbent", messages=baseline),
                dict(common, arm="sentence_deleted", messages=ablated),
            ])
            if split == "fresh":
                route = not original["text"].strip() or len(step["fields"]) >= 2
                packet, count = merge(original, additional[case]) if route else (original["text"], 0)
                assert packet.startswith(original["text"])
                trials.append(common | dict(
                    arm="second_lookup",
                    messages=reader.payload_for(step, packet, reader.BASE),
                    lookup_ms=original["latency_ms"] + (additional[case]["latency_ms"] if route else 0),
                    routed=route, lines_added=count,
                ))
    for trial in trials:
        trial["key"] = sha([trial["id"], trial["messages"]])
    return trials


def freeze():
    trials = design()
    counts = Counter((row["split"], row["arm"]) for row in trials)
    assert len(trials) == 54 * 2 + 84 * 3
    paths = [Path(__file__), HERE / "protocol.md", Path(reader.__file__)]
    for directory in DIRECTORIES.values():
        paths.extend(directory / p for p in
                     ("holdout.json", "holdout-gold.json", "source-first/packets.jsonl"))
    paths.append(reader.FRESH / "second-native.jsonl")
    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "ledger_run": RUN, "cap_microdollars": CAP, "concurrency": 3,
        "model": campaign.STUDENT, "max_output_tokens": reader.MAX_OUTPUT,
        "rows": {"/".join(key): count for key, count in counts.items()},
        "design_sha256": sha(trials),
        "sha256": {path.resolve().relative_to(reader.ROOT.parent).as_posix():
                   reader.digest_file(path) for path in paths},
    }
    with (HERE / "freeze.json").open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, indent=2)
        stream.write("\n")


def verify():
    manifest = reader.read(HERE / "freeze.json")
    for path, expected in manifest["sha256"].items():
        assert reader.digest_file(reader.ROOT.parent / path) == expected
    trials = design()
    assert sha(trials) == manifest["design_sha256"]
    return manifest, trials


def dispatch(manifest, trials):
    baseline = {r["key"] for r in trials if r["arm"] == "incumbent"}
    records = {r["key"]: r for r in rows(HERE / "receipts.jsonl")}
    started = {r["key"] for r in rows(HERE / "requests.jsonl")}
    if started - records.keys():
        raise RuntimeError("Unsettled prior request. Reconcile ledger before dispatch.")
    jobs = {r["key"]: r for r in trials if r["key"] not in baseline | records.keys()}
    if not jobs:
        return
    ledger = open_ledger(sha(manifest), RUN, CAP)
    model = metering.MeteredModel(
        role="student", key=dotenv_values(reader.ROOT.parents[2] / ".env.local",
                                         interpolate=False)["OPENROUTER_API_KEY"],
        model=campaign.STUDENT, rates=campaign.STUDENT_RATES, ledger=ledger,
        client=metering.post_json,
    )

    def invoke(trial):
        with metering.trace_scope(STAGE, case_id=trial["id"], candidate=trial["key"]):
            try:
                answer = model(trial["messages"], max_output_tokens=reader.MAX_OUTPUT)
            except ValueError as error:
                if not str(error).startswith("Incomplete student response; usage charged"):
                    raise
                return dict(key=trial["key"], id=trial["id"], answer="", status="incomplete")
        return dict(key=trial["key"], id=trial["id"], answer=answer, status="ok")

    ordered = list(jobs.values())
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for index in range(0, len(ordered), 3):
                batch = ordered[index:index + 3]
                for trial in batch:
                    reader.append(HERE / "requests.jsonl", trial)
                pending = [pool.submit(invoke, trial) for trial in batch]
                errors = []
                for future in pending:
                    try:
                        receipt = future.result()
                    except Exception as error:
                        errors.append(error)
                    else:
                        reader.append(HERE / "receipts.jsonl", receipt)
                if errors:
                    raise errors[0]
    finally:
        campaign.write_json(HERE / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN))


def ledger_records(run, stage):
    import sqlite3
    path = campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(path, uri=True)) as conn:
        result = conn.execute(
            """SELECT candidate_hash,u.receipt,u.elapsed_ms,c.prompt,c.completion,c.actual
                 FROM optimization_usage u JOIN calls c USING(id)
                WHERE u.run=? AND u.stage=? AND u.status='received'""",
            (run, stage),
        )
        return {record[0]: record[1:] for record in result}


def read_receipts(path):
    return {r["key"]: r for r in rows(path)}


def calculate(trials):
    previous, stats, gold = {}, {}, {}
    previous["regression"] = read_receipts(
        reader.REGRESSION / "reader-with-schema/trials.jsonl")
    previous["fresh"] = read_receipts(reader.OUT / "fresh-receipts.jsonl")
    stats["regression"] = ledger_records(ARCHIVED_RUN, "chrono.action")
    stats["fresh"] = ledger_records(reader.RUN, "fresh")
    own = read_receipts(HERE / "receipts.jsonl")
    own_stats = ledger_records(RUN, STAGE)
    for split, directory in DIRECTORIES.items():
        gold[split] = reader.read(directory / "holdout-gold.json")
    scores = {}
    for trial in trials:
        split, case, key = trial["split"], trial["id"], trial["key"]
        label = gold[split][case]
        hashed_key = hashlib.sha256(key.encode()).hexdigest()
        hosted = key in own
        receipt = own[key] if hosted else previous[split][key]
        provider, reader_ms, prompt, completion, microdollars = (
            own_stats if hosted else stats[split]
        )[hashed_key]
        assert provider is not None
        compact = {key: value for key, value in trial.items() if key != "messages"}
        scores.setdefault(split, []).append(compact | dict(
            history=label["history"], task=label["task"], actual_hosted_call=hosted,
            answer=receipt["answer"], status=receipt["status"], receipt=provider,
            reader_ms=reader_ms, prompt_tokens=prompt, completion_tokens=completion,
            microdollars=microdollars,
        ) | reader.grade_answer(receipt["answer"], label))

    summary = {}
    for split, split_scores in scores.items():
        metrics = reader.compare(split_scores)
        baseline = {r["id"]: r for r in split_scores if r["arm"] == "incumbent"}
        for arm, entry in metrics.items():
            cases = [r for r in split_scores if r["arm"] == arm]
            override = [r for r in cases if r["task"] in {"current_override", "explicit_override"}]
            entry.update(
                gate_count=sum(r["routed"] for r in cases),
                gate_rate=sum(r["routed"] for r in cases) / len(cases),
                appended_case_count=sum(r["lines_added"] > 0 for r in cases),
                changed_payload_count=sum(r["key"] != baseline[r["id"]]["key"] for r in cases),
                observed_ablation_calls=sum(r["actual_hosted_call"] for r in cases),
                override_gains=sum(r["success"] and not baseline[r["id"]]["success"]
                                   for r in override),
                override_losses=sum(not r["success"] and baseline[r["id"]]["success"]
                                    for r in override),
                override_baseline_errors=sum(not baseline[r["id"]]["success"] for r in override),
            )
        summary[split] = metrics
    summary["total_observed_ablation_calls"] = len(own)
    campaign.write_json(HERE / "scores.json", scores)
    campaign.write_json(HERE / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "dispatch", "score"))
    command = parser.parse_args().command
    if command == "freeze":
        freeze()
        return
    manifest, trials = verify()
    if command == "dispatch":
        dispatch(manifest, trials)
    else:
        calculate(trials)


if __name__ == "__main__":
    main()
