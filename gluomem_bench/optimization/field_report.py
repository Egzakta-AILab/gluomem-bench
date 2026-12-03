"""Reconcile scoped product outputs, action grades, wall times and provider costs."""

import argparse
import csv
import hashlib
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from statistics import fmean

from . import campaign
from .chrono_actions import grade, messages
from .chrono_reader import read_json, rows, sha
from .chrono_report import paired, percentile, usage
from .field_trial import ARMS, DIRECTORY, RUN, action_request, packets


def contains_value(phrase, text):
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.I) is not None


def retired_values(corpus, gold):
    retired = {}
    for history in corpus["histories"]:
        sources, removed = defaultdict(list), []
        for step in history["steps"]:
            op = step["op"]
            if op in {"write", "correct"}:
                sources[step["source"]].append(step["text"])
            elif op == "withdraw":
                removed.extend(sources.pop(step["source"], ()))
            elif op == "ask":
                ident = step["id"]
                retired[ident] = [
                    v
                    for v in gold[ident]["forbidden"]
                    if any(contains_value(v, passage) for passage in removed)
                ]
    return retired


def main(nominee=False, projection=False, projection_full=False):
    corpus = read_json(DIRECTORY / "holdout.json")
    labels = read_json(DIRECTORY / "holdout-gold.json")
    questions = {s["id"]: s for h in corpus["histories"] for s in h["steps"] if s["op"] == "ask"}
    lookup = packets(questions)
    arms = list(ARMS)
    results = read_json(DIRECTORY / "reader-with-schema/scores.json")
    trials = rows(DIRECTORY / "reader-with-schema/trials.jsonl")
    for enabled, arm, name in (
        (nominee, "optimized", "nominee"),
        (projection, "projection", "projection"),
        (projection_full, "projection-4k", "projection-4k"),
    ):
        if enabled:
            arms.append(arm)
            for row in rows(DIRECTORY / arm / "packets.jsonl"):
                lookup[arm, row["id"]] = row
            results.extend(read_json(DIRECTORY / f"reader-{name}/scores.json"))
            trials.extend(rows(DIRECTORY / f"reader-{name}/trials.jsonl"))
    if projection_full and not projection:
        trials.extend(rows(DIRECTORY / "reader-projection/trials.jsonl"))
    observed = {r["key"]: r for r in trials}
    required = {(a, q) for a in arms for q in questions}
    if (
        set(lookup) != required
        or {(r["arm"], r["id"]) for r in results} != required
        or len(required) != len(results)
    ):
        raise ValueError("Incomplete native or action receipt roster")
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        all_calls = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM calls JOIN optimization_usage USING(id) "
                "WHERE run LIKE 'dec03-field-%' ORDER BY id"
            )
        ]
    readers = {
        r["candidate_hash"]: r
        for r in all_calls
        if r["run"] in {
            RUN, "dec03-field-nominee-reader", "dec03-field-projection-reader",
            "dec03-field-projection-4k-reader",
        }
    }
    retired = retired_values(corpus, labels)
    audited = defaultdict(dict)
    for r in results:
        a, q = r["arm"], r["id"]
        p = lookup[a, q]
        key = sha([q, messages(action_request(questions[q]), p["text"], p.get("instructions"))])
        if r["response_key"] != (key if p["status"] == "ok" else None):
            raise ValueError("Input changed after grading")
        receipt = readers.get(hashlib.sha256(key.encode()).hexdigest())
        if r["response_key"] and (receipt is None or receipt["case_id"] != q):
            raise ValueError("Missing matched billing receipt")
        answer = observed[key]["answer"] if r["response_key"] else ""
        score = grade(answer, labels[q])
        if score["success"] != r["success"]:
            raise ValueError("Replayed action score differs from reader")
        audited[a][q] = {
            **r,
            "receipt": receipt,
            "bytes": len(p["text"].encode()),
            "retired_packet": any(contains_value(v, p["text"]) for v in retired[q]),
            "retired_answer": any(contains_value(v, answer) for v in retired[q]),
        }
    by_run = defaultdict(list)
    for r in all_calls:
        by_run[r["run"]].append(r)
    metrics = {}
    for a, items in audited.items():
        writer = (
            "baseline"
            if a in {"incumbent", "incumbent_field"}
            else "comparator"
            if a.startswith("mem0")
            else "source-first"
        )
        names = {"baseline": "dec03-field-incumbent-live", "comparator": "dec03-field-mem0-live"}
        writes = usage(by_run[names[writer]]) if a != "empty" and writer in names else usage([])
        operations = rows(DIRECTORY / writer / "writes.jsonl") if a != "empty" else []
        op_ms = [r["latency_ms"] for r in operations if "step" in r and "latency_ms" in r]
        calls = [r["receipt"] for r in items.values() if r["receipt"] is not None]
        rr = usage(calls)
        lat = [
            r["lookup_ms"] + r["receipt"]["elapsed_ms"]
            for r in items.values()
            if r["receipt"] and r["receipt"]["elapsed_ms"] is not None
        ]
        counters = defaultdict(Counter)
        for q, r in items.items():
            for bucket in (
                r["task"],
                "explicit subject" if questions[q].get("subject") else "implicit subject",
            ):
                counters[bucket]["n"] += 1
                counters[bucket]["correct"] += r["success"]
        metrics[a] = {
            "actions": len(items),
            "correct": sum(r["success"] for r in items.values()),
            "slot_accuracy": sum(r["correct_slots"] for r in items.values())
            / sum(r["slots"] for r in items.values()),
            "unserved": sum(r["answer_status"] != "ok" for r in items.values()),
            "invalid_schema": sum(not r["valid_schema"] for r in items.values()),
            "forbidden_answers": sum(r["stale_or_withdrawn_output"] for r in items.values()),
            "retired_value_packets": sum(r["retired_packet"] for r in items.values()),
            "retired_value_answers": sum(r["retired_answer"] for r in items.values()),
            "subgroups": dict(counters),
            "mean_bytes": fmean(r["bytes"] for r in items.values()),
            "p95_lookup_ms": percentile([r["lookup_ms"] for r in items.values()], 0.95),
            "p95_ask_ms": percentile(lat, 0.95),
            "write_latency_ms": sum(op_ms),
            "p95_mutation_ms": percentile(op_ms, 0.95),
            "write": writes,
            "reader": rr,
            "lifetime_tokens": sum(v["input_tokens"] + v["output_tokens"] for v in (rr, writes)),
            "lifetime_usd": rr["settled_usd"] + writes["settled_usd"],
            "paired": {
                base: paired(items.values(), audited[base])
                for base in ("incumbent", "mem0_history")
            },
        }
    campaign.write_json(
        DIRECTORY / "results.json",
        {
            "arms": metrics,
            "roster": len(questions),
            "histories": len(corpus["histories"]),
            "verified_comparisons": len(required),
            "iteration": usage(all_calls),
            "by_run": {k: usage(v) for k, v in by_run.items()},
            "shared_budget": campaign.budget_report(campaign.DEFAULT_LEDGER),
        },
    )
    with (DIRECTORY / "field-results.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        fields = (
            "correct",
            "actions",
            "slot_accuracy",
            "forbidden_answers",
            "retired_value_packets",
            "mean_bytes",
            "p95_lookup_ms",
            "p95_ask_ms",
            "lifetime_tokens",
            "lifetime_usd",
        )
        writer.writerow(("arm", *fields))
        for a in arms:
            writer.writerow((a, *(metrics[a][key] for key in fields)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nominee", action="store_true")
    parser.add_argument("--projection", action="store_true")
    parser.add_argument("--projection-full", action="store_true")
    main(**vars(parser.parse_args()))
