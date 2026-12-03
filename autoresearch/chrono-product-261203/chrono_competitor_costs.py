"""Attribute settled provider calls to native products and replay attempts."""

from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal
import json
import sqlite3
from statistics import median, quantiles

from chrono_competitor_results import LEDGER, OUT, RUN, rows


def timings(mutations):
    values = [row["latency_ms"] for row in mutations]
    return {"mutations": len(values), "sum_seconds": sum(values) / 1000,
            "p50_ms": median(values), "p95_ms": quantiles(values, n=100, method="inclusive")[94]}


def charge(receipts):
    # Ledger charges round each wire cost upward to whole microdollars.
    # The pricing caps bound each component, even when prompt caches discount actual input.
    input_bounds = [Decimal(0), Decimal(0)]
    output_bounds = [Decimal(0), Decimal(0)]
    for receipt in receipts:
        cost = receipt["actual"]
        prompt_cap = receipt["prompt"] * Decimal("0.30")
        completion_cap = receipt["completion"] * Decimal("1.20")
        assert cost is not None and cost - 1 <= prompt_cap + completion_cap
        input_bounds[0] += max(0, cost - 1 - completion_cap)
        input_bounds[1] += min(cost, prompt_cap)
        output_bounds[0] += max(0, cost - 1 - prompt_cap)
        output_bounds[1] += min(cost, completion_cap)
    return {"requests": len(receipts), "prompt_tokens": sum(r["prompt"] for r in receipts),
            "completion_tokens": sum(r["completion"] for r in receipts),
            "cached_prompt_tokens": sum(r["cached_tokens"] for r in receipts),
            "actual_usd": sum(r["actual"] for r in receipts) / 1_000_000,
            "input_usd_bounds": [float(n / 1_000_000) for n in input_bounds],
            "output_usd_bounds": [float(n / 1_000_000) for n in output_bounds]}


def run():
    native = json.loads((OUT / "measurements.json").read_bytes())
    retries = {}
    for name in native["retried"]:
        directory = OUT / name
        ids = {path.parent.name for path in directory.glob("cognee/*/result.json")}
        assert len(ids) == 1
        retries[ids.pop()] = directory
    with closing(sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        receipts = [dict(row) for row in db.execute("""SELECT id, stage, case_id, prompt, completion, actual,
                   receipt, cached_tokens FROM calls JOIN optimization_usage USING(id)
                   JOIN optimization_receipts USING(id) WHERE job=? ORDER BY id""", ("optimization/" + RUN,))]
    assert len(receipts) == sum(stage["requests"] for stage in native["cost_by_stage"].values())
    assert len({row["receipt"] for row in receipts if row["receipt"]}) == len(receipts)
    cohorts = defaultdict(list)
    for row in receipts:
        history = row["case_id"].split(":", 1)[0]
        # Every source addition in the measured Mem0 receipts is ~7.9k tokens.
        # Every Cognee processing/probe or correction receipt is below 1.6k.
        assert 7800 <= row["prompt"] <= 8000 or 0 < row["prompt"] < 1600
        arm = "mem0" if row["prompt"] >= 7800 else "cognee"
        assert arm != "mem0" or row["stage"] == "write"
        cohorts[arm, history].append(row)
    attributed = []
    result = {}
    for arm, product in native["arms"].items():
        accepted, superseded, old_mutations = [], [], []
        for history, measures in product["histories"].items():
            bucket = cohorts.pop((arm, history))
            stages = {"write": 2} if arm == "mem0" else {"write": 5, "correct": 2}
            if arm == "cognee" and history in retries:
                assert len(bucket) == 14 and bucket[6]["id"] < bucket[7]["id"]
                old, bucket = bucket[:7], bucket[7:]
                assert Counter(row["stage"] for row in old) == stages
                superseded.extend(old)
                old_mutations.extend(rows(OUT / arm / history / "writes.jsonl"))
                attributed.extend(dict(row, arm=arm, attempt="superseded") for row in old)
            assert len(bucket) == measures["accepted_attempt_provider_requests"]
            assert Counter(row["stage"] for row in bucket) == stages
            accepted.extend(bucket)
            attributed.extend(dict(row, arm=arm, attempt="accepted") for row in bucket)
        all_mutations = [m for h in product["histories"].values() for m in h["mutations"]]
        result[arm] = {"accepted_write": charge(accepted), "superseded_write": charge(superseded),
                       "lifetime_write": charge(accepted + superseded), "lifetime_native_query": charge([]),
                       "accepted_mutation_timing": timings(all_mutations),
                       "lifetime_mutation_timing": timings(all_mutations + old_mutations),
                       "accepted_history_elapsed_sum_s": sum(h["elapsed_s"] for h in product["histories"].values()),
                       "total_native_store_bytes": product["total_native_store_bytes"],
                       "median_lookup_ms": product["median_lookup_ms"],
                       "accepted_timing_by_operation": {op: timings([m for m in all_mutations if m["op"] == op])
                                                        for op in ("write", "correct", "withdraw")}}
    assert not cohorts and len(attributed) == len(receipts)
    assert sum(row["actual"] for row in attributed) == native["total_actual_micros"]
    report = {"ledger_job": "optimization/" + RUN,
              "allocation": "Prompt-token clusters, then per-history request counts and dispatch order. For each replayed Cognee history the first seven calls were superseded and the later seven accepted.",
              "prices": "Actual settled total per call. Provider input/output charge subfields were not retained. The bounds apply the configured $0.30/M input and $1.20/M output caps per receipt and allow for upward microdollar rounding.",
              "timing": "Observed native write/correct/withdraw wall durations summed over operations. Quantiles use linear interpolation. History elapsed sum includes reads and initialization. No global write-only elapsed clock was recorded.",
              "products": result,
              "attribution": sorted(attributed, key=lambda row: row["id"])}
    (OUT / "cost-by-product.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
