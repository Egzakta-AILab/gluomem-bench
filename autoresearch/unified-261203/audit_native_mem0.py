"""Audit native Mem0 acquisition coverage and local storage without opening gold."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
from statistics import median


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def latency(rows):
    times = sorted(row["latency_ms"] for row in rows)
    if not times:
        return None
    return {"median_ms": median(times), "p95_ms": times[ceil(len(times) * .95) - 1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    histories = json.loads(args.corpus.read_bytes())["histories"]
    requests = [s["id"] for h in histories for s in h["steps"] if s["op"] == "ask"]
    operations = [(h["id"], s["op"], s["source"], s["time"])
                  for h in histories for s in h["steps"] if s["op"] != "ask"]
    packets = json_lines(args.out / "packets.jsonl")
    current = json_lines(args.out / "current-packets.jsonl")
    detailed = json_lines(args.out / "historical-packets-details.jsonl")
    writes = [w for w in json_lines(args.out / "writes.jsonl") if "step" in w]
    assert [p["id"] for p in packets] == [p["id"] for p in current] == requests
    assert [p["id"] for p in detailed] == requests
    assert all(set(p) == {"id", "text", "status", "latency_ms"} for p in packets)
    assert all(len(p["text"].encode("utf-8")) <= 4096 for p in packets + current)
    assert all(p["text"] == d["text"] for p, d in zip(packets, detailed))
    assert [(w["history_id"], w["step"], w["source"], w["time"]) for w in writes] == operations
    store_sizes = {}
    per_history = {}
    by_id = {p["id"]: p for p in packets}
    for history in histories:
        scope = history["id"]
        folder = args.out / scope
        store_sizes[scope] = sum(
            p.stat().st_size for p in folder.rglob("*") if p.is_file() and p.suffix != ".jsonl"
        )
        queries = [by_id[s["id"]] for s in history["steps"] if s["op"] == "ask"]
        additions = [w for w in writes if w["history_id"] == scope and w["step"] == "write"]
        receipts_path = folder / "provider-receipts.jsonl"
        receipts = json_lines(receipts_path) if receipts_path.exists() else []
        per_history[scope] = {
            "requests": len(queries),
            "lookup": latency(queries),
            "empty_packets": sum(not p["text"] for p in queries),
            "writes": len(additions),
            "writes_with_actions": sum(bool((w["result"] or {}).get("actions")) for w in additions),
            "write_timing": latency(additions),
            "provider_calls_received": len(receipts),
            "provider_cost_usd": round(sum(r["total_usd"] for r in receipts), 8),
            "provider_input_tokens": sum(r["input_tokens"] for r in receipts),
            "provider_output_tokens": sum(r["output_tokens"] for r in receipts),
        }
    report = {
        "history_count": len(histories),
        "requests": len(requests),
        "retrieval_status": dict(Counter(p["status"] for p in packets)),
        "empty_packets": sum(not p["text"] for p in packets),
        "lookup": latency(packets),
        "current_lookup": latency(current),
        "historical_expansions": {p["id"]: p["lineage_status"] for p in detailed
                                  if p["lineage_status"] != "not_requested"},
        "writes": {op: {"statuses": dict(Counter(w["status"] for w in writes if w["step"] == op)),
                         "timing": latency([w for w in writes if w["step"] == op])}
                   for op in dict.fromkeys(w["step"] for w in writes)},
        "failed_writes": [w for w in writes if w["status"] != "ok"],
        "failed_retrievals": [p for p in detailed if p["status"] != "ok"],
        "native_store_bytes": sum(store_sizes.values()),
        "native_store_bytes_by_history": store_sizes,
        "per_history": per_history,
    }
    (args.out / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
