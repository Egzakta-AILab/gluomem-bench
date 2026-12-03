"""Audit stress provider cost attribution and benchmark attempt timings."""

from collections import Counter
from contextlib import closing
import hashlib
import json
import sqlite3
from decimal import Decimal

from chrono_competitor_costs import charge, timings
from chrono_competitor_results import HERE, LEDGER, rows

OUT = HERE / "stress/competitors"
RUN = "dec03-chrono-stress-competitors-live"


def metered_charge(receipts, attributed):
    summary = charge(receipts)
    inputs = outputs = original = Decimal(0)
    for row in receipts:
        item = attributed[row["id"]]
        details = item["provider_cost_details"] or {}
        prompt = details.get("upstream_inference_prompt_cost")
        completion = details.get("upstream_inference_completions_cost")
        if prompt is None or completion is None:
            return summary
        prompt, completion, reported = [Decimal(str(n)) for n in (prompt, completion, item["provider_total_usd"])]
        if abs(prompt + completion - reported) > Decimal("0.000000001"):
            return summary
        inputs += prompt
        outputs += completion
        original += reported
    return {**summary, "wire_input_usd": float(inputs), "wire_output_usd": float(outputs),
            "wire_total_usd": float(original)}


def run():
    native = json.loads((OUT / "measurements.json").read_bytes())
    packets = rows(OUT / "packets.jsonl")
    with closing(sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        ledger = {r["id"]: dict(r) for r in db.execute("""SELECT id, stage, case_id, candidate_hash,
                 prompt, completion, actual, held, receipt, cached_tokens
                 FROM calls JOIN optimization_usage USING(id)
                 LEFT JOIN optimization_receipts USING(id) WHERE job=?""", ("optimization/" + RUN,))}
    attributed, products = {}, {}
    for arm, summary in native["arms"].items():
        digest = hashlib.sha256(arm.encode()).hexdigest()
        cases = {row_id: row for row_id, row in ledger.items() if row["candidate_hash"] == digest}
        by_stage = Counter()
        for path in (OUT / arm).glob("*/provider-receipts.jsonl"):
            for receipt in rows(path):
                row_id = receipt["ledger_id"]
                assert row_id in cases and row_id not in attributed
                row = cases[row_id]
                assert (row["case_id"], row["receipt"], row["stage"], row["prompt"], row["completion"]) == (
                    receipt["case"], receipt["receipt"], receipt["op"], receipt["input_tokens"], receipt["output_tokens"])
                attributed[row_id] = {**row, "arm": arm, "provider_cost_details": receipt["cost_details"],
                                      "provider_total_usd": receipt["total_usd"]}
                by_stage[row["stage"]] += 1
        mutations = [m for h in summary["histories"].values() for m in h["mutations"]]
        accepted_packets = [p for p in packets if p["arm"] == arm and p["status"] == "ok"]
        read_sizes = [len(p["text"].encode()) for p in accepted_packets]
        lookup_timing = timings(accepted_packets)
        lookup_timing["queries"] = lookup_timing.pop("mutations")
        write = [r for r in cases.values() if r["actual"] is not None and r["stage"] != "ask"]
        query = [r for r in cases.values() if r["actual"] is not None and r["stage"] == "ask"]
        products[arm] = {"write": metered_charge(write, attributed), "native_query": metered_charge(query, attributed),
                         "p50_lookup_ms": summary["median_lookup_ms"], "ask_status": summary["ask_status"],
                         "lookup": lookup_timing,
                         "packet_bytes": {"total": sum(read_sizes), "nonempty": sum(size > 0 for size in read_sizes),
                                          "max": max(read_sizes), "within_3_bytes_of_cap": sum(size >= 4093 for size in read_sizes)},
                         "mutation_status": summary["mutation_status"],
                         "receipts_by_stage": dict(by_stage),
                         "unsettled_usd": sum(r["held"] for r in cases.values() if r["actual"] is None) / 1e6,
                         "store_bytes": summary["total_native_store_bytes"], "all_mutations": timings(mutations),
                         "timing_by_operation": {op: timings([m for m in mutations if m["op"] == op])
                                                 for op in ("write", "correct", "withdraw")},
                         "history_elapsed_sum_s": sum(h["elapsed_s"] for h in summary["histories"].values())}
    assert set(attributed) == {row_id for row_id, row in ledger.items() if row["actual"] is not None}
    assert sum(r["actual"] for r in attributed.values()) == native["total_actual_micros"]
    result = {"run": RUN, "packet_count": native["packet_count"], "products": products,
              "attribution": [attributed[key] for key in sorted(attributed)],
              "unsettled": [row for row_id, row in ledger.items() if row_id not in attributed],
              "prices": "Actual cost is the settled provider charge rounded per call. Wire components are summed only when every receipt's upstream components reconcile to the unrounded bill. Bounds use the configured maximum rates.",
              "timing": "Summed native operation wall durations. Histories may run concurrently, and replay elapsed includes reads and initialization."}
    (OUT / "cost-by-product.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
