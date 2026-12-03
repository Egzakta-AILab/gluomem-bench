"""Analyze the frozen public native benchmark offline using its read-only ledger."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import combinations
from math import ceil
from pathlib import Path
from statistics import fmean, median

from .campaign import budget_report
from .multitask_objective import TaskKey, objective

BENCH = Path(__file__).resolve().parents[2]
DEFAULT_PUBLIC = BENCH / "autoresearch/unified-261203/public"
DEFAULT_LEDGER = BENCH.parent / "tmp/deepseek-suite-50/openrouter.sqlite"
NATIVE = ("gluo", "mem0", "cognee")
ARMS = (*NATIVE, "oracle", "empty")
READER_RUN = "dec03-unified-public-reader"


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def timings(values):
    values = sorted(v for v in values if v is not None)
    n = len(values)
    return {
        "n": n,
        "p50_ms": median(values) if n else None,
        "p95_ms": values[ceil(0.95 * n) - 1] if n else None,
    }


def index(items, key):
    mapped = {}
    for item in items:
        token = key(item)
        if token in mapped:
            raise ValueError(f"Duplicate key: {token}")
        mapped[token] = item
    return mapped


def account(items):
    settled = [row for row in items if row["actual"] is not None]
    return {
        "calls": len(items),
        "received": len(settled),
        "pending": len(items) - len(settled),
        "accounted_usd": sum(row["actual"] for row in settled) / 1e6,
        "pending_hold_usd": sum(row["held"] for row in items if row["actual"] is None) / 1e6,
        "input_tokens": sum(row["prompt"] or 0 for row in settled),
        "output_tokens": sum(row["completion"] or 0 for row in settled),
        "cached_input_tokens": sum(row["cached_tokens"] or 0 for row in settled),
        "reasoning_tokens": sum(row["reasoning_tokens"] or 0 for row in settled),
    }


def meters(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return db.execute(
            """SELECT usage.run, usage.stage, usage.case_id, calls.actual, calls.held,
                      calls.prompt, calls.completion, receipts.cached_tokens,
                      receipts.reasoning_tokens
                 FROM optimization_usage AS usage JOIN calls USING (id)
                 LEFT JOIN optimization_receipts AS receipts USING (id)
                WHERE usage.run IN (?, ?, ?)""",
            (READER_RUN, "dec03-unified-public-mem0", "dec03-unified-public-cognee"),
        ).fetchall()


def stage_cost(arm, ledger):
    native = [row for row in ledger if row["run"] == f"dec03-unified-public-{arm}"]
    writer = [row for row in native if row["stage"] != "ask"] if arm in NATIVE else []
    lookup = [row for row in native if row["stage"] == "ask"] if arm in NATIVE else []
    answer = [
        row for row in ledger if row["run"] == READER_RUN and row["stage"] == f"joint.answer.{arm}"
    ]
    grade = [
        row for row in ledger if row["run"] == READER_RUN and row["stage"] == f"joint.grade.{arm}"
    ]
    return {
        "native_writer": account(writer),
        "native_lookup": account(lookup),
        "reader": account(answer),
        "benchmark_grading": account(grade),
        "serving_writer_lookup_reader": account(writer + lookup + answer),
    }


def packet_rows(root, arm, oracle, roster):
    if arm == "oracle":
        return [row for row in oracle.values() if row["status"] == "ok"]
    if arm == "empty":
        return [{"id": ident, "status": "ok", "text": ""} for ident in roster]
    main = root / arm / "packets.jsonl"
    paths = [main] if main.exists() else sorted((root / arm).glob("by-family/*/packets.jsonl"))
    return [row for path in paths for row in rows(path)]


def score_group(ids, roster, trials):
    if not ids:
        return None
    keys = tuple(roster[i] for i in ids)
    result = objective(keys, {roster[i]: trials[i] for i in ids if i in trials})
    # Trial packets have text only; the common objective's ID-based support
    # counters cannot identify support in those packets.
    for stratum in result["strata"]:
        del stratum["failures"]["incomplete_annotated_evidence"]
        del stratum["failures"]["failed_with_all_annotated_evidence"]
    return result


def coverage(ids, packets, trials):
    return {
        "expected_questions": len(ids),
        "missing_packet_records": [i for i in ids if i not in packets],
        "packet_statuses": dict(Counter(packets[i]["status"] for i in ids if i in packets)),
        "empty_ok_packets": [
            i
            for i in ids
            if i in packets and packets[i]["status"] == "ok" and not packets[i]["text"]
        ],
        "missing_trial_records": [i for i in ids if i not in trials],
        "trial_statuses": dict(Counter(trials[i]["status"] for i in ids if i in trials)),
        "scored_questions": sum(i in trials and trials[i]["value"] is not None for i in ids),
    }


def arm_report(root, arm, roster, oracle, ledger):
    packets = index(packet_rows(root, arm, oracle, roster), lambda row: row["id"])
    if packets.keys() - roster.keys() or any(
        len(p["text"].encode()) > 4096 for p in packets.values()
    ):
        raise ValueError(f"Unexpected or oversized {arm} packet")
    path = root / "graded" / arm
    graded = path / "packets.json"
    signatures = read(graded) if graded.exists() else {}
    if any(
        i not in packets or sig != sha([packets[i]["status"], packets[i]["text"]])
        for i, sig in signatures.items()
    ):
        raise ValueError(f"Changed {arm} packets after grading")
    case_ids = {k: i for i, k in roster.items()}
    trials = index(
        rows(path / "trials.jsonl"),
        lambda row: case_ids[
            TaskKey(**{k: row[k] for k in ("dataset", "task", "group", "example")})
        ],
    )
    if any(i not in signatures for i in trials):
        raise ValueError(f"{arm} trial without frozen packet")
    for ident, trial in trials.items():
        packet = packets[ident]["text"].encode()
        if (
            trial["bytes"] != len(packet)
            or trial["packet_sha256"] != hashlib.sha256(packet).hexdigest()
        ):
            raise ValueError(f"{arm} trial differs from its frozen packet")

    def summarize(ids):
        lookup = {
            i: packets[i].get("latency_ms")
            for i in ids
            if i in packets and packets[i]["status"] == "ok"
        }
        ask = {
            i: trials[i].get("ask_ms")
            for i in ids
            if i in trials and trials[i]["status"] != "reader_failed"
        }
        return {
            **coverage(ids, packets, trials),
            "lookup": timings(lookup.values()),
            "ask": timings(ask.values()),
            "lookup_plus_ask": timings(
                lookup[i] + ask[i]
                for i in lookup.keys() & ask.keys()
                if lookup[i] is not None and ask[i] is not None
            ),
            "scores": score_group(ids, roster, trials),
        }

    # The oracle has a restricted denominator fixed by the evidence annotation.
    ids = [i for i in roster if arm != "oracle" or oracle[i]["status"] == "ok"]
    report = summarize(ids)
    report["by_family"] = {
        family: summarize([i for i in ids if roster[i].dataset == family])
        for family in dict.fromkeys(k.dataset for k in roster.values())
    }
    report["cost"] = stage_cost(arm, ledger)
    return report, trials


def ingestion(public, families):
    gluo = rows(public / "gluo" / "writes.jsonl")
    mem0 = rows(public / "mem0" / "writes.jsonl")
    mem0_audit = public / "mem0" / "audit.json"
    mem0_sizes = read(mem0_audit)["native_store_bytes_by_history"] if mem0_audit.exists() else {}
    results = {arm: {} for arm in NATIVE}
    for row in families:
        family = row["dataset"]
        scope = f"public-{family}"
        gluo_writes = [w for w in gluo if w["group"] == scope]
        mem0_writes = [w for w in mem0 if w["history_id"] == scope and w.get("step") == "write"]
        results["gluo"][family] = {
            "expected_pages": row["pages"],
            "completed_page_writes": len(gluo_writes),
            "page_write_latency": timings(w["latency_ms"] for w in gluo_writes),
            "native_store_bytes": None,
        }
        results["mem0"][family] = {
            "expected_pages": row["pages"],
            "completed_page_writes": sum(w["status"] == "ok" for w in mem0_writes),
            "page_writes_with_native_action": sum(
                bool((w["result"] or {}).get("actions")) for w in mem0_writes
            ),
            "page_write_latency": timings(
                w["latency_ms"] for w in mem0_writes if w["status"] == "ok"
            ),
            "native_store_bytes": mem0_sizes.get(scope),
        }
        cognee_path = public / "cognee" / "by-family" / scope / "measurement.json"
        cognee = read(cognee_path) if cognee_path.exists() else {}
        results["cognee"][family] = {
            "expected_pages": row["pages"],
            "verified_native_pages": cognee.get("verified_pages"),
            "batch_write_latency_ms": cognee.get("write_latency_ms"),
            "native_store_bytes": cognee.get("native_store_bytes"),
            "terminal_status": cognee.get("status"),
        }
    return results


def paired(eligible, roster, trials):
    paired_rows = {}
    for arm in (*NATIVE, "empty"):
        matched = [
            i
            for i in eligible
            if all(trials[a].get(i, {}).get("value") is not None for a in (arm, "oracle"))
        ]
        arm_score = score_group(matched, roster, trials[arm])
        oracle_score = score_group(matched, roster, trials["oracle"])
        complete = bool(eligible) and matched == eligible
        paired_rows[arm] = {
            "eligible_count": len(eligible),
            "matched_ids": matched,
            "unpaired_ids": [i for i in eligible if i not in matched],
            "complete": complete,
            "mean_oracle_minus_arm": fmean(
                trials["oracle"][i]["value"] - trials[arm][i]["value"] for i in matched
            )
            if complete
            else None,
            "macro_oracle_minus_arm": oracle_score["fitness"] - arm_score["fitness"]
            if complete
            else None,
            "family_oracle_minus_arm": {
                family: oracle_score["datasets"][family] - value
                for family, value in arm_score["datasets"].items()
            }
            if complete
            else None,
        }
    return paired_rows


def compare_pairs(ids, trials):
    """Compare normalized task scores on the same requests, including partial credit."""
    result = {}
    for left, right in combinations(NATIVE, 2):
        counts = Counter()
        for i in ids:
            a, b = (trials[arm].get(i, {}).get("value") for arm in (left, right))
            if a is None or b is None:
                counts["ungraded"] += 1
            elif abs(a - b) < 1e-9:
                counts["equal"] += 1
            else:
                counts["left_higher" if a > b else "right_higher"] += 1
        result[f"{left}-{right}"] = dict(counts)
    return result


def iteration_budget(ledger_path):
    sql = """
        SELECT run, count(*), coalesce(sum(actual), 0),
               coalesce(sum(CASE WHEN actual IS NULL THEN held ELSE 0 END), 0)
        FROM calls JOIN optimization_usage USING(id)
        WHERE run LIKE 'dec03-unified-%'
        GROUP BY run ORDER BY run
    """
    with closing(sqlite3.connect(ledger_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        records = {
            name: {"requests": n, "settled_usd": settled / 1e6, "pending_usd": pending / 1e6}
            for name, n, settled, pending in db.execute(sql)
        }
    return {
        "phases": records,
        "settled_usd": round(sum(r["settled_usd"] for r in records.values()), 6),
        "pending_usd": round(sum(r["pending_usd"] for r in records.values()), 6),
        "whole_campaign": budget_report(ledger_path),
    }


def analyze(public, ledger_path):
    freeze = read(public / "freeze.json")
    corpus = read(public / "inputs" / "holdout.json")
    if sha(corpus) != freeze["corpus_hash"]:
        raise ValueError("Corpus hash differs from frozen public input")
    roster = {i: TaskKey(**fields) for i, fields in freeze["cases"].items()}
    ask_ids = [
        step["id"]
        for history in corpus["histories"]
        for step in history["steps"]
        if step["op"] == "ask"
    ]
    oracle = read(public / "inputs" / "annotated-evidence.json")
    if (
        len(ask_ids) != len(roster)
        or set(ask_ids) != roster.keys()
        or oracle.keys() != roster.keys()
    ):
        raise ValueError("Public roster differs across freeze, corpus and oracle")
    eligible = [
        i
        for i in roster
        if oracle[i]["status"] == "ok" and oracle[i]["all_support_ingested"] is True
    ]
    ledger = meters(ledger_path)
    arms, trials = {}, {}
    for arm in ARMS:
        arms[arm], trials[arm] = arm_report(public, arm, roster, oracle, ledger)
    return {
        "corpus_hash": freeze["corpus_hash"],
        "question_count": len(roster),
        "all_native_trials_scored": all(arms[a]["scored_questions"] == len(roster) for a in NATIVE),
        "source_coverage": [
            {
                **family,
                "ingested_byte_fraction": family["ingested_bytes"] / family["raw_source_bytes"],
                "ingested_unit_fraction": family["ingested_units"] / family["source_units"],
            }
            for family in freeze["families"]
        ],
        "oracle_availability": {
            "available_ids": [i for i in roster if oracle[i]["status"] == "ok"],
            "unsupported_ids": [i for i in roster if not oracle[i]["support_count"]],
            "annotated_unavailable_ids": [
                i for i in roster if oracle[i]["support_count"] and oracle[i]["status"] != "ok"
            ],
            "available_but_support_excluded_ids": [
                i
                for i in roster
                if oracle[i]["status"] == "ok" and oracle[i]["all_support_ingested"] is False
            ],
            "eligible_paired_ids": eligible,
        },
        "arms": arms,
        "native_ingestion": ingestion(public, freeze["families"]),
        "paired_oracle": paired(eligible, roster, trials),
        "paired_native_win_counts": compare_pairs(roster, trials),
        "benchmark_ledger_total": account(ledger),
        "iteration_budget": iteration_budget(ledger_path),
        "timing_protocol": "Lookup and reader elapsed time. p50 is median and p95 nearest rank.",
        "macro_protocol": (
            "Average within history, task and dataset. Missing planned grades contribute zero."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, default=DEFAULT_PUBLIC)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze(args.public, args.ledger)
    out = args.out or args.public / "analysis.json"
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(out)


if __name__ == "__main__":
    main()
