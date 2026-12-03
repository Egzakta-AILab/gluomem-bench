import collections
import json
import math
import statistics
from pathlib import Path

root = Path("gluomem-bench/autoresearch/chrono-product-261203")
def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
def percentile(xs, q):
    return round(sorted(xs)[math.ceil(q * len(xs)) - 1], 3)
def timing(xs):
    return {"p50_ms": round(statistics.median(xs),3), "p95_ms": percentile(xs,.95)}
def summarize(split):
    packetrows = lines(root / "gluo" / f"packets-{split}.jsonl")
    receipts = lines(root / "gluo" / f"writes-{split}.jsonl")
    histories = json.loads((root / f"{split}.json").read_text(encoding="ascii"))["histories"]
    asks = {
        e["id"]: e for h in histories for e in h["steps"] if e["op"] == "ask"
    }
    expected_writes = sum(sum(e["op"] != "ask" for e in h["steps"]) for h in histories)
    sizes = [row["store_bytes"] for row in receipts if "store_bytes" in row]
    mut = [row for row in receipts if "latency_ms" in row]
    assert len(sizes) == len(histories)
    assert len(mut) == expected_writes
    usage = json.loads((root / "gluo" / f"usage-{split}.json").read_text(encoding="utf-8"))
    report = {
        "histories": len(histories), "questions": len(asks),
        "store_total_bytes": sum(sizes), "store_median_bytes": statistics.median(sizes),
        "store_min_bytes": min(sizes), "store_max_bytes": max(sizes),
        "writes": len(mut),
        "write_latencies": {
            op: timing([r["latency_ms"] for r in mut if r["step"] == op])
            for op in {r["step"] for r in mut}
        },
        "write_provider": usage["run"]["student"],
        "arms": {},
    }
    base = {r["id"]: r for r in packetrows if r["arm"] == "gluo_base"}
    for arm in sorted({r["arm"] for r in packetrows}):
        rows = [r for r in packetrows if r["arm"] == arm]
        assert len(rows) == len(asks)
        assert {r["id"] for r in rows} == asks.keys()
        assert all(len(r["text"].encode("utf-8")) <= 4096 for r in rows)
        history_ids = [
            r["id"] for r in rows if "Superseded historical evidence" in r["text"]
        ]
        assert all(asks[i]["task"] == "historical" for i in history_ids)
        scope_violations = [
            r["id"] for r in rows
            if asks[r["id"]]["task"] in {"withdrawal", "surviving_source"}
            and any(e["id"] == "primary" for e in r["evidence"])
        ]
        report["arms"][arm] = {
            "errors": [r["id"] for r in rows if r["status"] != "ok"],
            "empty_packets": sum(not r["text"] for r in rows),
            "identical_to_base": sum(r["text"] == base[r["id"]]["text"] for r in rows),
            "same_evidence_unordered": sum(
                collections.Counter(r["text"].splitlines())
                == collections.Counter(base[r["id"]]["text"].splitlines())
                for r in rows
            ),
            "mean_packet_bytes": round(statistics.mean(len(r["text"].encode("utf-8")) for r in rows),1),
            "matched_history_request_ids": history_ids,
            "primary_available_after_withdrawal_ids": scope_violations,
            "latency": timing([r["latency_ms"] for r in rows]),
        }
    (root / "gluo" / f"metrics-{split}.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(split, report)
for split in ("holdout","train"):
    if (root / "gluo" / f"usage-{split}.json").exists():
        summarize(split)

