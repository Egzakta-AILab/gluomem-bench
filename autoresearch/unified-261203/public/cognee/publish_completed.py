"""Publish finished family outputs without touching the live stores or ledger."""

import hashlib
import json
import os
import sqlite3
from contextlib import closing

from acquire import CORPUS, HERE, RUN, prior


def atomic_write(path, content):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def main():
    histories = json.loads(CORPUS.read_bytes())["histories"]
    index = {}
    for history in histories:
        scope = history["id"]
        history_dir = HERE / "cognee" / scope
        recovered = history_dir / "recovered-result.json"
        path = recovered if recovered.exists() else history_dir / "result.json"
        if path.exists():
            try:
                index[scope] = json.loads(path.read_bytes())
            except json.JSONDecodeError:
                continue  # A result in the process of being written is not terminal yet.
    if not index:
        print("No terminal families yet", flush=True)
        return
    raw = HERE / "runtime/packets.jsonl"
    packets = {}
    if raw.exists():
        # Ignore a possible partial last row while another family is appending.
        lines = raw.read_bytes().split(b"\n")[:-1]
        for line in lines:
            row = json.loads(line)
            request_id = row["id"]
            assert request_id not in packets and len(row["text"].encode()) <= 4096
            packets[request_id] = {key: row[key] for key in ("id", "text", "status", "latency_ms")}
    ledger = (prior.SUITE / "openrouter.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(ledger, uri=True, timeout=10)) as db:
        for history in histories:
            scope = history["id"]
            if scope not in index:
                continue
            out = HERE / "by-family" / scope
            result = index[scope]
            old_measurement = out / "measurement.json"
            if old_measurement.exists():
                old = json.loads(old_measurement.read_bytes())
                if old["status"] == result["status"] and old.get("publication_version") == 3:
                    continue
            asks = [step["id"] for step in history["steps"] if step["op"] == "ask"]
            observed = packets
            if result["status"] == "recovered":
                recovery = HERE / "cognee" / scope / "readback/packets.jsonl"
                recovered_rows = [json.loads(line) for line in recovery.read_bytes().splitlines()]
                observed = {row["id"]: {key: row[key] for key in ("id", "text", "status", "latency_ms")}
                            for row in recovered_rows}
                assert set(observed) == set(asks)
            rows = [observed.get(i, {"id": i, "text": "", "status": "missing", "latency_ms": None}) for i in asks]
            case_ids = asks + [row[0] for row in db.execute(
                "SELECT DISTINCT case_id FROM optimization_usage WHERE run=? AND substr(case_id,1,?)=?",
                (RUN, len(scope) + 1, scope + ":"),
            )]
            placeholders = ",".join("?" for _ in case_ids)
            calls, received, cost, held, inputs, outputs = db.execute(
                f"""SELECT COUNT(*), COUNT(actual), COALESCE(SUM(actual),0),
                    COALESCE(SUM(CASE WHEN actual IS NULL THEN held END),0),
                    COALESCE(SUM(prompt),0), COALESCE(SUM(completion),0)
                    FROM calls JOIN optimization_usage USING(id)
                    WHERE run=? AND case_id IN ({placeholders})""", (RUN, *case_ids),
            ).fetchone()
            batch_path = HERE / "cognee" / scope / "batches.jsonl"
            batches = [json.loads(line) for line in batch_path.read_text(encoding="utf-8").splitlines()] if batch_path.exists() else []
            out.mkdir(parents=True, exist_ok=True)
            packet_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            packet_path = out / "packets.jsonl"
            if not packet_path.exists() or packet_path.read_text(encoding="utf-8") != packet_text:
                atomic_write(packet_path, packet_text)
            original = json.loads((batch_path.parent / "result.json").read_bytes())
            atomic_write(out / "measurement.json", json.dumps({
                **result, "publication_version": 3, "run": RUN, "scope": scope, "expected_requests": len(asks),
                "first_attempt_status": original["status"], "final_status": result["status"],
                "packets_sha256": hashlib.sha256(packet_path.read_bytes()).hexdigest(),
                "ok_requests": sum(row["status"] == "ok" for row in rows),
                "expected_pages": sum(step["op"] == "write" for step in history["steps"]),
                "verified_pages": result.get("coverage_after_original_ingestion", sum(b["page_count"] for b in batches)),
                "write_latency_ms": sum(b["latency_ms"] for b in batches) if batches else None,
                "ingestion_attempt_wall_seconds": result["seconds"],
                "calls": calls, "settled": received, "cost_usd": cost / 1e6, "held_usd": held / 1e6,
                "input_tokens": inputs, "output_tokens": outputs,
            }, indent=2) + "\n")
            print(scope, result["status"], sum(row["status"] == "ok" for row in rows), "of", len(asks), flush=True)


if __name__ == "__main__":
    main()
