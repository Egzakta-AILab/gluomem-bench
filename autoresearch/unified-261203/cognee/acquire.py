"""Replay the frozen invented histories through the pinned native Cognee graph."""

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
AUTORESEARCH = HERE.parents[1]
sys.path.insert(0, str(AUTORESEARCH / "chrono-product-261203"))
import chrono_competitors as prior

CORPUS = AUTORESEARCH / "decision-reader-261203/holdout-fresh/holdout.json"
RUN = "dec03-unified-cognee"
CAP = 2_500_000


class Gateway(prior.MeteredGateway):
    def handle(self, path, body):
        if path == "/v1/chat/completions":
            body["provider"] = {
                "data_collection": "deny",
                "max_price": {"prompt": 0.30, "completion": 1.20, "request": 0},
            }
        return super().handle(path, body)


def ledger_for(corpus, run, cap):
    path = prior.SUITE / "openrouter.sqlite"
    fingerprint = prior.p.digest(corpus)
    try:
        return prior.Ledger(path, run, cap, fingerprint)
    except ValueError as exc:
        if str(exc) != "Run name already used; inspect receipts before a new run":
            raise
    ledger = object.__new__(prior.Ledger)
    ledger.uri = path.resolve().as_uri() + "?mode=rw"
    ledger.run, ledger.cap = run, cap
    with closing(ledger.connect()) as db:
        existing = db.execute("SELECT cap, fingerprint FROM optimization_runs WHERE run=?", (run,)).fetchone()
    if existing != (cap, fingerprint):
        raise ValueError("Resume requires the original corpus and cap")
    return ledger


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def latencies(rows):
    samples = sorted(row["latency_ms"] for row in rows if row["latency_ms"] is not None)
    if not samples:
        return {"n": 0, "p50_ms": None, "p95_ms": None}
    return {"n": len(samples), "p50_ms": samples[math.ceil(0.50 * len(samples)) - 1],
            "p95_ms": samples[math.ceil(0.95 * len(samples)) - 1]}


def acquire_history(history, ledger, key, root):
    out = root / "cognee" / history["id"]
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        print(history["id"], "already started; preserving existing receipts", flush=True)
        return
    started = time.monotonic()
    encoder = prior.p.make_embedder(prior.p.config())
    status = "completed"
    with prior.ReaderClient(headers={"Authorization": "Bearer " + key}, timeout=90, follow_redirects=False) as client:
        gateway = Gateway(client, encoder, ledger, "cognee", out)
        try:
            asyncio.run(prior.replay_cog(gateway, out, history))
        except Exception as exc:
            status = "failed"
            prior.p.dump(out / "error.json", {"error": type(exc).__name__, "reason": str(exc)[:260]})
        finally:
            gateway.server.shutdown()
            gateway.server.server_close()
    prior.p.dump(out / "result.json", {
        "status": status,
        "seconds": time.monotonic() - started,
        "native_store_bytes": sum(p.stat().st_size for p in (out / "native").rglob("*") if p.is_file()),
        "provider_requests": gateway.requests,
    })
    print(history["id"], status, flush=True)


def summarize(histories, ledger, root, *, batched=False):
    raw = read_rows(root / "runtime/packets.jsonl")
    received = {row["id"]: row for row in raw}
    assert len(received) == len(raw)
    if batched:
        for recovered in (root / "cognee").glob("*/recovered-result.json"):
            rows = read_rows(recovered.parent / "readback/packets.jsonl")
            recovered_by_id = {row["id"]: row for row in rows}
            assert len(recovered_by_id) == len(rows)
            received.update(recovered_by_id)
    ids = [step["id"] for history in histories for step in history["steps"] if step["op"] == "ask"]
    assert len(set(ids)) == len(ids) and set(received) <= set(ids)
    packets = []
    for request_id in ids:
        row = received.get(request_id, {"id": request_id, "text": "", "status": "missing", "latency_ms": None})
        assert len(row["text"].encode("utf-8")) <= 4096
        packets.append({key: row[key] for key in ("id", "text", "status", "latency_ms")})
    temporary = root / "packets.tmp"
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in packets), encoding="utf-8")
    temporary.replace(root / "packets.jsonl")
    write_filename = "batches.jsonl" if batched else "writes.jsonl"
    writes = [row for path in sorted((root / "cognee").glob(f"*/{write_filename}")) for row in read_rows(path)]
    write_counts = Counter(step["op"] for history in histories for step in history["steps"] if step["op"] != "ask")
    stores = []
    for path in (root / "cognee").glob("*/result.json"):
        recovered = path.with_name("recovered-result.json")
        stores.append(json.loads((recovered if recovered.exists() else path).read_bytes()))
    with closing(ledger.connect()) as db:
        calls, settled, cost, holds, inputs, outputs = db.execute(
            """SELECT COUNT(*), COUNT(actual), COALESCE(SUM(actual),0),
               COALESCE(SUM(CASE WHEN actual IS NULL THEN held END),0),
               COALESCE(SUM(prompt),0), COALESCE(SUM(completion),0) FROM calls WHERE job=?""",
            ("optimization/" + ledger.run,),
        ).fetchone()
        usage = db.execute(
            """SELECT stage, COUNT(*), COUNT(actual), COALESCE(SUM(actual),0),
               COALESCE(SUM(prompt),0), COALESCE(SUM(completion),0)
               FROM calls JOIN optimization_usage USING(id) WHERE run=? GROUP BY stage""",
            (ledger.run,),
        ).fetchall()
    prior.p.dump(root / "measurement.json", {
        "run": ledger.run, "cap_usd": ledger.cap / 1e6, "cost_usd": cost / 1e6,
        "unsettled_holds_usd": holds / 1e6, "calls": calls, "settled": settled,
        "input_tokens": inputs, "output_tokens": outputs,
        "usage_by_operation": {op: {"calls": count, "settled": done, "cost_usd": used / 1e6,
                                      "input_tokens": ins, "output_tokens": outs}
                               for op, count, done, used, ins, outs in usage},
        "packet_status": Counter(row["status"] for row in packets),
        "search_latency": latencies(row for row in packets if row["status"] == "ok"),
        "planned_writes": write_counts,
        "write_timing_unit": "native batch" if batched else "native operation",
        "write_status": {op: Counter(row["status"] for row in writes if row["op"] == op)
                         for op in ("write", "correct", "withdraw")},
        "write_latency": {op: latencies(row for row in writes if row["op"] == op and row["status"] == "ok")
                          for op in ("write", "correct", "withdraw")},
        "completed_native_stores": len(stores), "native_store_bytes": sum(row["native_store_bytes"] for row in stores),
        "native_history": "no source version-history path exposed by the pinned graph adapter",
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    histories = json.loads(CORPUS.read_bytes())["histories"]
    assert len(histories) == 12 and sum(step["op"] == "ask" for h in histories for step in h["steps"]) == 84
    assert prior.COG.is_file() and (prior.ADAPTERS / "capacity-worker/cognee_graph.py").is_file()
    if args.check:
        print("12 histories / 84 requests; pinned Cognee interpreter and adapter present")
        return
    root = HERE
    # The inherited packet writer appends under its process-wide lock. Keep its raw
    # target separate from the ordered shared-reader manifest assembled below.
    prior.OUT = root / "runtime"
    prior.OUT.mkdir(exist_ok=True)
    ledger = ledger_for(CORPUS, RUN, CAP)
    if not args.summarize:
        key = os.environ.pop("OPENROUTER_API_KEY", None) or prior.p.dotenv_values(prior.WORK.parent / ".env.local")["OPENROUTER_API_KEY"]
        os.environ.update(HF_HUB_CACHE=str(prior.ADAPTERS / "tokenizer-cache"), TRANSFORMERS_OFFLINE="1")
        prior.prepare_cognee_worker()
        with patch.object(asyncio, "create_subprocess_exec", prior.scoped_cognee_worker), ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(acquire_history, history, ledger, key, root) for history in histories]
            for future in futures:
                future.result()
    summarize(histories, ledger, root)


if __name__ == "__main__":
    main()
