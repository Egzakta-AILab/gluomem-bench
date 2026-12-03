"""Replay the frozen field panel on the native Mem0 comparator."""

import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from gluomem_bench.bench.mem0 import close_mem0_memory
from gluomem_bench.optimization import campaign, chrono_gluo, metering

from replay_incumbent import emit, historical_request

HERE = Path(__file__).resolve().parent
OUT = HERE / "comparator"
RUN = "dec03-field-mem0-live"
sys.path.insert(0, str(HERE.parent / "chrono-product-261203"))
from chrono_competitors import MeteredGateway, ReaderClient, document, memory_instance


def packet_text(units):
    return "\n".join(units).encode("utf-8")[:4096].decode("utf-8", errors="ignore")


def search(memory, scope, step, versions, packets, history_packets):
    started = perf_counter()
    try:
        hits = memory.search(step["query"], filters={"user_id": scope}, top_k=10)["results"]
        units = [f"[{(hit.get('metadata') or {}).get('event_time', '')}] {hit['memory']}" for hit in hits]
        status, error = "ok", None
    except Exception as exc:
        hits, units = [], []
        status, error = "error", f"{type(exc).__name__}: {exc}"
    ordinary = dict(id=step["id"], text=packet_text(units), status=status,
                    error=error, latency_ms=(perf_counter()-started)*1000)
    emit(packets, **ordinary)
    previous = []
    proof = "not_requested"
    if historical_request(step["query"]):
        proof = "candidate_absent"
        for hit in hits:
            native_id = hit["id"]
            if native_id not in versions:
                continue
            original_time, corrected_time = versions[native_id]
            try:
                history = memory.history(native_id)
                update = next(
                    event for event in reversed(history)
                    if event["event"] == "UPDATE" and event["new_memory"] == hit["memory"]
                    and event.get("old_memory")
                )
            except (StopIteration, KeyError, ValueError):
                proof = "unverified"
                continue
            previous.append(
                f"[{original_time}] Native previous version, superseded by the correction at "
                f"{corrected_time}: {update['old_memory']}"
            )
        if previous:
            proof = "expanded"
    emit(history_packets, **{**ordinary, "text": packet_text(units + previous),
                             "latency_ms": (perf_counter()-started)*1000, "lineage_status": proof})


def mutate(memory, gateway, hid, step, written, versions):
    source = step["source"]
    metadata = {"source": source, "event_time": step["time"]}
    op = step["op"]
    if op == "write":
        seen = len(gateway.responses)
        actions = memory.add([{"role": "user", "content": document(step)}],
                             user_id=hid, infer=True, metadata=metadata)["results"]
        if len(gateway.responses) == seen:
            raise RuntimeError("Missing native Mem0 model extraction")
        written[source] = step["time"]
        return {"actions": actions, "extraction": gateway.responses[seen:]}

    items = memory.get_all(filters={"user_id": hid}, top_k=1000)["results"]
    ids = [item["id"] for item in items if (item.get("metadata") or {}).get("source") == source]
    if not ids:
        raise LookupError("Source has no native Mem0 memories")
    if op == "correct":
        memory.update(ids[0], text=step["text"], metadata=metadata)
        versions[ids[0]] = (written[source], step["time"])
        for stale in ids[1:]:
            memory.delete(stale)
    elif op == "withdraw":
        for stale in ids:
            memory.delete(stale)
            versions.pop(stale, None)
    return {"resolved_ids": ids, "retained_id": ids[0] if op == "correct" else None}


def replay_history(history, encoder, ledger, key, packets, history_packets, writes):
    hid = history["id"]
    folder = OUT / hid
    folder.mkdir()
    os.environ["MEM0_DIR"] = str(folder / "mem0-home")
    written, versions = {}, {}
    with ReaderClient(headers={"Authorization": "Bearer " + key}, timeout=90,
                      follow_redirects=False) as client:
        gateway = MeteredGateway(client, encoder, ledger, "mem0", folder)
        try:
            memory = memory_instance(gateway, folder)
            try:
                for step in history["steps"]:
                    if step["op"] == "ask":
                        search(memory, hid, step, versions, packets, history_packets)
                        continue
                    gateway.phase = step["op"]
                    gateway.case = f"{hid}:{step['source']}:{step['time']}"
                    started = perf_counter()
                    try:
                        details = mutate(memory, gateway, hid, step, written, versions)
                        status, error = "ok", None
                    except Exception as exc:
                        details, status, error = None, "error", f"{type(exc).__name__}: {exc}"
                    emit(writes, history_id=hid, step=step["op"], source=step["source"],
                         time=step["time"], status=status, error=error, result=details,
                         latency_ms=(perf_counter()-started)*1000)
            finally:
                close_mem0_memory(memory)
        finally:
            gateway.server.shutdown()
            gateway.server.server_close()
    emit(writes, history_id=hid, provider_requests=gateway.requests,
         store_bytes=sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()))
    print(hid, flush=True)


def main():
    key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(
        campaign.HERE.parents[3] / ".env.local"
    ).get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY is required")
    corpus = (HERE / "holdout.json").read_bytes()
    _, encoder, _ = chrono_gluo.build_runtime("none")
    if hasattr(encoder, "_load"):
        encoder._load()
    OUT.mkdir(exist_ok=False)
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER, RUN, metering.micros(1.20), hashlib.sha256(corpus).hexdigest(),
    )
    try:
        with ExitStack() as stack:
            files = [stack.enter_context((OUT / name).open("w", encoding="utf-8"))
                     for name in ("mem0.jsonl", "mem0_history.jsonl", "writes.jsonl")]
            for history in json.loads(corpus)["histories"]:
                replay_history(history, encoder, ledger, key, *files)
    finally:
        campaign.write_json(OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN))


if __name__ == "__main__":
    main()

