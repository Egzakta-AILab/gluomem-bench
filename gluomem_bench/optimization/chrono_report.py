"""Audit matched action results and attribute provider receipts to each product path."""

import hashlib
import math
import random
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from statistics import fmean

from . import campaign
from .chrono_actions import grade, messages
from .chrono_reader import ARMS, OUT, RUN, packets, read_json, rows, sha


def percentile(values, f):
    return sorted(values)[max(0, math.ceil(f * len(values)) - 1)] if values else None


def usage(records):
    return {
        "requests": len(records),
        "input_tokens": sum(r["prompt"] or 0 for r in records),
        "output_tokens": sum(r["completion"] or 0 for r in records),
        "settled_usd": sum(r["actual"] or 0 for r in records) / 1e6,
        "pending_usd": sum(r["held"] for r in records if r["actual"] is None) / 1e6,
    }


def paired(items, baseline):
    by_history = defaultdict(list)
    triplet = Counter()
    for row in items:
        delta = int(row["success"]) - int(baseline[row["id"]]["success"])
        by_history[row["history"]].append(delta)
        triplet[delta] += 1
    groups = [fmean(values) for _, values in sorted(by_history.items())]
    rng = random.Random(51877)
    replications = [fmean(rng.choices(groups, k=len(groups))) for _ in range(5000)]
    return {
        "delta": fmean(groups),
        "wins": triplet[1],
        "ties": triplet[0],
        "losses": triplet[-1],
        "history_bootstrap_95": [percentile(replications, 0.025), percentile(replications, 0.975)],
    }


def main():
    labels = read_json(OUT / "holdout-gold.json")
    histories = read_json(OUT / "holdout.json")["histories"]
    questions = {s["id"]: s["query"] for h in histories for s in h["steps"] if s["op"] == "ask"}
    available = packets(questions)
    frozen = read_json(OUT / "reader/scores.json")
    cache = {r["key"]: r for r in rows(OUT / "reader/trials.jsonl")}
    roster = {(arm, ident) for arm in ARMS for ident in questions}
    if (
        set(available) != roster
        or {(r["arm"], r["id"]) for r in frozen} != roster
        or len(frozen) != len(roster)
    ):
        raise ValueError("Frozen results or final product packets incomplete")
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        records = [
            dict(r)
            for r in db.execute(
                """SELECT * FROM calls JOIN optimization_usage USING(id)
               WHERE run LIKE 'dec03-chrono-%' ORDER BY id"""
            )
        ]
    reader = {r["candidate_hash"]: r for r in records if r["run"] == RUN}
    arms = defaultdict(dict)
    target_versions = defaultdict(set)
    for label in labels.values():
        if label["task"] in {"current", "correction"}:
            target_versions[label["history"]].update(label["values"].values())

    def mentions(text, values):
        return any(re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", text, re.I) for v in values)

    for row in frozen:
        arm, ident = row["arm"], row["id"]
        p = available[arm, ident]
        payload = messages(questions[ident], p["text"], p.get("instructions"))
        token = sha([ident, payload])
        if row["response_key"] != (token if p["status"] == "ok" else None):
            raise ValueError("Final packet differs from scored input; refresh the matched reader")
        actual = cache[token]["answer"] if row["response_key"] else ""
        if grade(actual, labels[ident])["success"] != row["success"]:
            raise ValueError("Saved action outcome disagrees with exact replay")
        forbidden = set(labels[ident]["forbidden"])
        versions = target_versions[row["history"]]
        arms[arm][ident] = {
            **row,
            "disallowed_target_in_packet": mentions(p["text"], forbidden & versions),
            "disallowed_target_in_answer": mentions(actual, forbidden & versions),
            "neighbor_value_in_answer": mentions(actual, forbidden - versions),
        }
    metrics = {}
    for arm, by_id in arms.items():
        served, latencies = [], []
        tasks = defaultdict(list)
        for ident, row in by_id.items():
            tasks[row["task"]].append(row)
            if row["response_key"]:
                r = reader[hashlib.sha256(row["response_key"].encode()).hexdigest()]
                if r["case_id"] != ident:
                    raise ValueError("Receipt identity mismatch")
                served.append(r)
                if r["elapsed_ms"] is not None:
                    latencies.append(r["elapsed_ms"] + row["lookup_ms"])
        metrics[arm] = {
            "actions": len(by_id),
            "correct": sum(r["success"] for r in by_id.values()),
            "schema_failures": sum(not r["valid_schema"] for r in by_id.values()),
            "unserved": sum(r["answer_status"] != "ok" for r in by_id.values()),
            "forbidden_answer": sum(r["stale_or_withdrawn_output"] for r in by_id.values()),
            "wrong_project_answers": sum(r["neighbor_value_in_answer"] for r in by_id.values()),
            "inapplicable_target_version_answers": sum(
                r["disallowed_target_in_answer"] for r in by_id.values()
            ),
            "withdrawn_packet": sum(
                r["disallowed_target_in_packet"]
                for r in by_id.values()
                if r["task"] in ("withdrawal", "surviving_source")
            ),
            "tasks": {t: sum(r["success"] for r in items) for t, items in sorted(tasks.items())},
            "median_packet_bytes": percentile([r["packet_bytes"] for r in by_id.values()], 0.5),
            "reader_attributed": usage(served),
            "lookup_plus_reader_ms": {
                "n": len(latencies),
                "p50": percentile(latencies, 0.5),
                "p95": percentile(latencies, 0.95),
            },
            "vs": {
                b: paired(by_id.values(), arms[b]) for b in ("empty", "gluo_base", "mem0", "cognee")
            },
        }
    by_run = defaultdict(list)
    for r in records:
        by_run[r["run"]].append(r)
    total = usage(records)
    if total["settled_usd"] + total["pending_usd"] > 12:
        raise ValueError("Iteration accounting exceeded approved exposure")
    campaign.write_json(
        OUT / "results.json",
        {
            "arms": metrics,
            "histories": len(histories),
            "unique_questions": len(questions),
            "distinct_reader_receipts": len(reader),
            "verified_arm_questions": len(roster),
            "iteration": total,
            "by_run": {k: usage(v) for k, v in sorted(by_run.items())},
            "shared_budget": campaign.budget_report(campaign.DEFAULT_LEDGER),
            "notes": "Each arm is attributed the reader receipt it would incur alone. Campaign "
            "accounting pays once for identical requests on a question. Intervals resample "
            "the observed histories. Workflow templates recur.",
        },
    )


if __name__ == "__main__":
    main()
