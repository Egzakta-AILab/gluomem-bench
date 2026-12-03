"""Reconcile completed native replays and verify packet coverage."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median

HERE = Path(__file__).resolve().parent
OUT = HERE / "competitors"
LEDGER = HERE.parents[2] / "tmp/deepseek-suite-50/openrouter.sqlite"
RUN = "dec03-chrono-competitors-live"


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def by_key(packets):
    index = {(row["arm"], row["id"]): row for row in packets}
    if len(index) != len(packets):
        raise ValueError("Duplicate arm and query in packet file")
    return index


def file_bytes(directory):
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def run(retry_names):
    histories = json.loads((HERE / "holdout.json").read_bytes())["histories"]
    expected = {step["id"]: history["id"] for history in histories for step in history["steps"] if step["op"] == "ask"}
    path = OUT / "packets.jsonl"
    originals = OUT / "initial-packets.jsonl"
    replacements = {}
    packets = by_key(rows(originals if originals.exists() else path))
    for retry in retry_names:
        root = OUT / retry
        overrides = by_key(rows(root / "packets.jsonl"))
        retry_histories = {(arm, expected[query]) for arm, query in overrides}
        for arm, history in retry_histories:
            complete = {(arm, query) for query, ident in expected.items() if ident == history}
            if not complete <= overrides.keys():
                raise ValueError(f"Retry contains a partial history: {retry}")
        for arm, query in overrides:
            history = expected[query]
            replacements[arm, history] = root / arm / history
        packets.update(overrides)
    expected_keys = {(arm, query) for arm in ("mem0", "cognee") for query in expected}
    if set(packets) != expected_keys:
        raise ValueError(f"Packet coverage differs, missing={expected_keys - set(packets)}")
    if any(len(row["text"].encode()) > 4096 for row in packets.values()):
        raise ValueError("Packet exceeded reader limit")

    measures = {}
    for arm in ("mem0", "cognee"):
        evidence = [row for (name, _), row in packets.items() if name == arm]
        measures[arm] = {"ask_status": dict(Counter(row["status"] for row in evidence)),
                         "median_lookup_ms": median(row["latency_ms"] for row in evidence),
                         "histories": {}}
        for history in histories:
            ident = history["id"]
            directory = replacements.get((arm, ident), OUT / arm / ident)
            mutations = rows(directory / "writes.jsonl")
            assert len(mutations) == sum(step["op"] != "ask" for step in history["steps"])
            result = json.loads((directory / "result.json").read_bytes())
            db_bytes = (file_bytes(directory / "native/system") + file_bytes(directory / "native/data")
                        if arm == "cognee" else file_bytes(directory / "qdrant") + (directory / "history.db").stat().st_size)
            measures[arm]["histories"][ident] = dict(native_store_bytes=db_bytes,
                elapsed_s=result["seconds"], accepted_attempt_provider_requests=result["provider_requests"],
                mutations=[{k: row[k] for k in ("op", "status", "latency_ms")} for row in mutations])
        attempts = measures[arm]["histories"].values()
        measures[arm]["accepted_attempt_provider_requests"] = sum(row["accepted_attempt_provider_requests"] for row in attempts)
        measures[arm]["total_native_store_bytes"] = sum(row["native_store_bytes"] for row in attempts)
        measures[arm]["mutation_status"] = dict(Counter(row["op"] + ":" + row["status"]
            for attempt in attempts for row in attempt["mutations"]))
    with closing(sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        totals = con.execute("""SELECT stage, COUNT(*), SUM(COALESCE(actual, 0)),
            SUM(CASE WHEN actual IS NULL THEN held ELSE 0 END), SUM(prompt), SUM(completion)
            FROM calls JOIN optimization_usage USING(id) WHERE job=? GROUP BY stage""", ("optimization/" + RUN,))
        costs = {stage: dict(requests=count, actual_micros=actual, unsettled_micros=held,
                             prompt_tokens=prompt, completion_tokens=completion)
                 for stage, count, actual, held, prompt, completion in totals}
    replacement = OUT / "packets.new.jsonl"
    replacement.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in packets.values()), encoding="utf-8")
    if not originals.exists():
        originals.write_bytes(path.read_bytes())
    replacement.replace(path)
    result = {"run": RUN, "packet_count": len(packets), "retried": sorted(retry_names),
              "native_versions": {"mem0ai": "2.2.1", "cognee": "1.6.5"},
              "replay": {
                  "mem0": "Native inference on each add, local Qdrant search, update and delete by native memory IDs found via source metadata.",
                  "cognee": "Native add and cognify, incremental update and dataset source deletion, scoped graph context ordered by native ranking.",
                  "embeddings": "Shared local pinned MiniLM, 384 dimensions.",
                  "generation": "deepseek/deepseek-v4.1-flash-1017, temperature zero, OpenRouter data collection denied.",
                  "cold_start": "Cognee returns empty evidence before the first dataset creation. Mem0 searches its empty local collection.",
                  "store_bytes": "Mem0 Qdrant and history SQLite. Cognee native system databases and source data. Excludes application logs and shared embedding weights.",
              },
              "total_actual_micros": sum(stage["actual_micros"] for stage in costs.values()),
              "total_unsettled_micros": sum(stage["unsettled_micros"] for stage in costs.values()),
              "cost_by_stage": costs, "arms": measures}
    (OUT / "measurements.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("retry", nargs="*")
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if args.stress:
        HERE = HERE / "stress"
        OUT = HERE / "competitors"
        RUN = "dec03-chrono-stress-competitors-live"
    run(args.retry)
