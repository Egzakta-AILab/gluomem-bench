"""Offline SQLite diagnostic for selected recall and complete owner exports."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import gluomem
from gluomem.client.sdk import EmbeddedMemoryClient

from gluomem_bench.bench.m1 import _config


def measure(action: Callable[[], None], runs: int) -> dict[str, float]:
    action()
    times = []
    for _ in range(runs):
        start = perf_counter()
        action()
        times.append((perf_counter() - start) * 1000)
    result = {"runs": runs, "median_ms": round(median(times), 3)}
    if runs >= 20:
        result["p95_ms"] = round(sorted(times)[int(runs * 0.95) - 1], 3)
    return result


def main() -> None:
    print(gluomem.__file__)
    with (
        TemporaryDirectory() as tmp,
        EmbeddedMemoryClient.open(Path(tmp) / "scale.mind", cfg=_config("mock")) as client,
    ):
        db = client.db
        ids = [f"agenda-{i}" for i in range(256)]
        for i, eid in enumerate(ids):
            client.ingest_event(
                event_id=eid,
                source_ref="meeting/" + eid,
                messages=[{"message_id": "m", "role": "user", "content": f"Juniper agenda {i}"}],
            )

        def recall() -> None:
            hits = client.recall("Juniper", k=5, only_event_ids=ids, kinds=["episode"]).hits
            assert len(hits) == 5

        print(json.dumps({"selected_256": measure(recall, 40)}))
        previous = len(ids)
        for size in (1000, 10000, 50000):
            # Export scales with stored frames. Extra rows need neither vectors nor citations.
            with db.transaction():
                db.executemany(
                    "INSERT INTO sessions (gop_id) VALUES (?)",
                    [(str(i),) for i in range(previous, size)],
                )
                db.executemany(
                    "INSERT INTO memory_frames (frame_type,gop_id,content) VALUES ('I',?,?)",
                    [(str(i), str(i)) for i in range(previous, size)],
                )
            previous = size

            def export(expected: int = size) -> None:
                result = client.export_memories()
                assert len(result["active_memories"]) == expected

            calls: list[str] = []
            db.conn.set_trace_callback(calls.append)
            try:
                export()
            except sqlite3.OperationalError as exc:
                if "too many SQL variables" not in str(exc):
                    raise
                print(json.dumps({"frames": size, "error": str(exc)}))
                continue
            finally:
                db.conn.set_trace_callback(None)
            print(json.dumps({"frames": size, "statements": len(calls), **measure(export, 5)}))


if __name__ == "__main__":
    main()
