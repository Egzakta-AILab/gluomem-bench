"""Observe the resident verified eligible corpus size of a running stress replay."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from gluomem.search.sources import format_source_evidence, load_recall_sources
from gluomem.storage.scope import MemoryScope, eligible_sql, scope_sql
from gluomem.timeutil import now_utc_iso, utc_key

OUT = Path(__file__).parent / "gluo"


class ReadOnlySQLite:
    dialect = "sqlite"

    def __init__(self, db):
        self.db = db

    def fetchall(self, statement, params):
        return self.db.execute(statement, params).fetchall()


def read_snapshot(path):
    scope = MemoryScope("chrono-product", "fictional-operator", path.stem)
    clock = utc_key(now_utc_iso())
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        view = ReadOnlySQLite(db)
        frames = view.fetchall(
            f"SELECT id,event_time FROM memory_frames WHERE {scope_sql()} AND {eligible_sql()}",
            (*scope.as_tuple(), clock),
        )
        witnesses = load_recall_sources(
            view, [f["id"] for f in frames], scope=scope, now_key=clock,
        )
        units = {}
        for frame in frames:
            for witness in witnesses.get(frame["id"], []):
                pointer = witness.source_ref, witness.message_id, witness.verbatim_span
                units.setdefault(pointer, format_source_evidence(
                    witness, event_time=frame["event_time"],
                ))
        return {
            "active_frames": len(frames),
            "verified_units": len(units),
            "unique_sources": len({key[0] for key in units}),
            "formatted_utf8_bytes": sum(len(unit.encode("utf-8")) + 1 for unit in units.values()),
        }


def main():
    output = OUT / "eligible-corpus-observed.json"
    records = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    for path in OUT.glob("tmp*/fy*-stress.mind"):
        try:
            snapshot = read_snapshot(path)
        except sqlite3.OperationalError:
            continue  # The writer may be replacing a transient database file.
        previous = records.get(path.stem, {}).get("formatted_utf8_bytes", 0)
        if snapshot["formatted_utf8_bytes"] > previous:
            records[path.stem] = snapshot
    output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(records))


if __name__ == "__main__":
    main()
