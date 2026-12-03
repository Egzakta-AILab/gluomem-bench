"""Summarize frozen stress evidence directly from delivered GluoMem receipts."""
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
GLUO = ROOT / "gluo"
PACKET_LIMIT = 4096


def get_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def get_lines(name):
    return [json.loads(row) for row in (GLUO / name).read_text(encoding="utf-8").splitlines()]


def stats(numbers):
    numbers = sorted(numbers)
    return dict(
        p50=round(statistics.median(numbers), 3),
        p95=round(numbers[math.ceil(len(numbers) * .95) - 1], 3),
        min=round(numbers[0], 3),
        max=round(numbers[-1], 3),
    )


def evidence_coverage(packet, truth, query):
    """List non-null answer values present in a delivered memory packet."""
    required = [value for value in truth["values"].values() if value is not None]
    lower = packet.lower()
    lower_query = query.lower()
    return {
        "needed": [v for v in required if v.lower() not in lower_query],
        "present": [v for v in required if v.lower() in lower and v.lower() not in lower_query],
        "interfering": [v for v in truth["forbidden"] if v.lower() in lower],
    }


def main():
    histories = get_json("holdout.json")["histories"]
    queries = {step["id"]: step for h in histories for step in h["steps"] if step["op"] == "ask"}
    gold = get_json("holdout-gold.json")
    packets = get_lines("packets-holdout.jsonl")
    writes = get_lines("writes-holdout.jsonl")
    assert set(queries) == set(gold)
    assert len(writes) == 84  # 80 mutations and four finalized store sizes
    assert len(packets) == len(queries) * 4
    assert all(len(row["text"].encode()) <= PACKET_LIMIT for row in packets)
    rows = defaultdict(list)
    for item in packets:
        rows[item["arm"]].append(item)
    base = {row["id"]: row["text"] for row in rows["gluo_base"]}
    report = dict(
        questions=len(queries),
        histories=len(histories),
        largest_observed_witness_eligible_store=get_json("gluo/eligible-corpus-observed.json"),
        finalized_store_bytes={
            r["history_id"]: r["store_bytes"] for r in writes if "store_bytes" in r
        },
        raw_standing_bytes={
            h["id"]: sum(
                len(s["text"].encode()) for s in h["steps"] if s.get("source", "").startswith("standing-")
            ) for h in histories
        },
        writes={
            op: stats([r["latency_ms"] for r in writes if r.get("step") == op])
            for op in ("write", "correct", "withdraw")
        },
        provider=get_json("gluo/usage-holdout.json")["run"]["student"],
        arms={},
    )
    admitted_spans = defaultdict(set)
    for receipt in writes:
        if not receipt.get("source", "").startswith("standing-"):
            continue
        for frame in receipt["result"]["frames"]:
            if frame["status"] != "active":
                continue
            for witness in frame["provenance"]:
                if witness["span_verified"] and witness["verbatim_span"]:
                    admitted_spans[receipt["history_id"]].add(
                        (witness["source_ref"], witness["verbatim_span"])
                    )
    report["active_verified_standing_verbatim_at_admission_bytes"] = {
        history: sum(len(passage.encode()) for _, passage in passages)
        for history, passages in admitted_spans.items()
    }
    needed_deltas = defaultdict(list)
    for arm, batch in rows.items():
        assert {row["id"] for row in batch} == set(queries)
        diagnostics = {}
        for row in batch:
            identity = row["id"]
            packet = row["text"]
            diagnostics[identity] = evidence_coverage(packet, gold[identity], queries[identity]["query"])
            diagnostics[identity]["packet_bytes"] = len(packet.encode())
            if arm == "gluo_base":
                diagnostics[identity]["in_sdk_shortlist"] = evidence_coverage(
                    "\n".join(unit["text"] for unit in row["evidence"]),
                    gold[identity], queries[identity]["query"],
                )["present"]
            diagnostics[identity]["packed_source_ids"] = sorted({
                unit["id"] for unit in row["evidence"] if unit["text"] + "\n" in packet
            })
            task = queries[identity]["task"]
            if diagnostics[identity]["needed"]:
                needed_deltas[arm,task].append(diagnostics[identity]["needed"] == diagnostics[identity]["present"])
        report["arms"][arm] = dict(
            errors=[row["id"] for row in batch if row["status"] != "ok"],
            identical_to_base=sum(row["text"] == base[row["id"]] for row in batch),
            same_unordered_units_as_base=sum(
                Counter(row["text"].splitlines()) == Counter(base[row["id"]].splitlines()) for row in batch
            ),
            same_source_set_as_base=None,
            delivered_source_count=stats([len(v["packed_source_ids"]) for v in diagnostics.values()]),
            absent_target_case_ids=sorted(i for i,v in diagnostics.items() if v["needed"] != v["present"]),
            packet_bytes=stats([v["packet_bytes"] for v in diagnostics.values()]),
            lookup_ms=stats([row["latency_ms"] for row in batch]),
            full_target_coverage_by_task={
                task: {"covered": sum(values), "asks": len(values)}
                for (label,task), values in needed_deltas.items() if label == arm
            },
            interfering_evidence_count=sum(bool(value["interfering"]) for value in diagnostics.values()),
            original_or_corrected_primary_after_withdrawal=sorted(
                row["id"] for row in batch if queries[row["id"]]["task"] in {"withdrawal","surviving_source"}
                and "primary" in diagnostics[row["id"]]["packed_source_ids"]
            ),
            per_request=diagnostics,
        )
    base_rows = report["arms"]["gluo_base"]["per_request"]
    for value in report["arms"].values():
        value["same_source_set_as_base"] = sum(
            r["packed_source_ids"] == base_rows[i]["packed_source_ids"]
            for i,r in value["per_request"].items()
        )
    (GLUO / "metrics-holdout.json").write_text(json.dumps(report, indent=2)+"\n",encoding="utf-8")
    print(json.dumps({
        arm: {k: v for k,v in row.items() if k != "per_request"}
        for arm,row in report["arms"].items()
    }, indent=2))


if __name__ == "__main__":
    main()


