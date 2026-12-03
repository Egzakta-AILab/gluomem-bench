"""Expand stored pre-withdrawal Mem0 candidates via the native history API."""

import argparse
from contextlib import closing
from datetime import datetime
import json
import os
import sqlite3
import time

from chrono_competitor_results import HERE, OUT, rows

os.environ.update(MEM0_TELEMETRY="False", MEM0_DIR=str(OUT / "mem0/ebd8d8344522/mem0-home"))
from mem0 import Memory
from mem0.memory.storage import SQLiteManager


def as_of(history, packet, out):
    folder = out / "mem0" / history["id"]
    receipts = rows(folder / "writes.jsonl")
    steps = history["steps"]
    asks = [i for i, step in enumerate(steps) if step.get("task") == "historical"]
    assert len(asks) == 1
    ask_index = asks[0]
    correct_index, = [i for i, step in enumerate(steps) if step["op"] == "correct"]
    withdraw_index, = [i for i, step in enumerate(steps) if step["op"] == "withdraw"]
    assert correct_index < ask_index < withdraw_index
    write_receipt, = [r for r in receipts if r["op"] == "write" and r["source"] == steps[correct_index]["source"]]
    update_receipt, = [r for r in receipts if r["op"] == "correct"]
    delete_receipt, = [r for r in receipts if r["op"] == "withdraw"]
    assert all(r["status"] == "ok" for r in (write_receipt, update_receipt, delete_receipt))
    memory_id = update_receipt["native"]["retained_id"]
    added, = [a for a in write_receipt["native"]["actions"] if a["id"] == memory_id and a["event"] == "ADD"]
    assert memory_id in delete_receipt["native"]["resolved_ids"]

    manager = SQLiteManager()
    uri = (folder / "history.db").resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as terminal:
            # The native update watermark precedes native deletion. The frozen replay
            # step order, synchronous operation receipts and the contemporaneous
            # search packet jointly prove that the update was visible at the ask.
            times = dict(terminal.execute("SELECT event, updated_at FROM history WHERE memory_id=?", (memory_id,)))
            corrected_at = times["UPDATE"]
            assert datetime.fromisoformat(corrected_at) < datetime.fromisoformat(times["DELETE"])
            terminal.backup(manager.connection)
        with manager.connection:
            manager.connection.execute("DELETE FROM history WHERE COALESCE(updated_at, created_at)>?", (corrected_at,))
        memory = object.__new__(Memory)
        memory.db = manager
        native = memory.history(memory_id)
        assert [row["event"] for row in native] == ["ADD", "UPDATE"]
        original, corrected = native
        assert original["new_memory"] == corrected["old_memory"] == added["memory"]
        expected_current = f"[{update_receipt['time']}] {corrected['new_memory']}"
        if expected_current not in packet["text"].splitlines():
            return packet["text"], {"lineage_status": "candidate_absent",
                                    "limitation": "The corrected native record was absent from the original historical query packet."}
        historical = f"[{write_receipt['time']}] Native previous version, superseded by the correction at {update_receipt['time']}: {corrected['old_memory']}"
        text = "\n".join((packet["text"], historical)).encode()[:4096].decode(errors="ignore")
        return text, {"lineage_status": "expanded", "memory_id": memory_id, "native_update_id": corrected["id"], "native_as_of": corrected_at,
                      "prior_lookup_receipt": packet["id"], "source_time": write_receipt["time"]}
    finally:
        manager.connection.close()


def main(stress):
    root = HERE / "stress" if stress else HERE
    out = root / "competitors"
    histories = json.loads((root / "holdout.json").read_bytes())["histories"]
    packets = {p["id"]: p for p in rows(out / "packets.jsonl") if p["arm"] == "mem0"}
    output = []
    for history in histories:
        ask, = [s for s in history["steps"] if s.get("task") == "historical"]
        packet = packets[ask["id"]]
        start = time.monotonic()
        try:
            text, proof = as_of(history, packet, out)
        except (AssertionError, KeyError, ValueError, sqlite3.Error) as exc:
            if not stress:
                raise
            text = packet["text"]
            proof = {"lineage_status": "unverified", "limitation": "Could not prove native record identity and prior lineage.",
                     "error_class": type(exc).__name__}
        output.append({"arm": "mem0_history", "id": packet["id"], "text": text, "status": packet["status"],
                       "latency_ms": packet["latency_ms"] + (time.monotonic() - start) * 1000,
                       "proof": proof})
    assert len(output) == (4 if stress else 12)
    (out / "history-probe.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in output), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress", action="store_true")
    main(parser.parse_args().stress)
