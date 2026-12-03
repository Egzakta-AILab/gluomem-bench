"""Measure an exact, immutable-generation disk index for eligible transcript projections."""

import math
import sqlite3
import struct
import tempfile
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter

from . import campaign
from . import turn_policy_trial as trial
from .chrono_reader import read_json, sha
from .conversation_transfer import STOP, TurnIndex, units
from .multitask_search import _terms
from .unified_public import dated

OUT = trial.OUT.parent.parent / "combine-261203/disk"
POST = struct.Struct("<IId")


class DiskTurns:
    """One writer replaces a complete caller-approved projection in a single transaction."""

    def __init__(self, connection):
        self.db = connection
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS lexicon(
                scope TEXT, term TEXT, postings BLOB, PRIMARY KEY (scope, term)
            ) WITHOUT ROWID
        """)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS excerpts(
                scope TEXT, ordinal INTEGER, excerpt TEXT, PRIMARY KEY (scope, ordinal)
            ) WITHOUT ROWID
        """)

    @contextmanager
    def snapshot(self):
        self.db.execute("SAVEPOINT disk_turn_projection")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK TO disk_turn_projection")
            raise
        finally:
            self.db.execute("RELEASE disk_turn_projection")

    def replace(self, scope, text):
        chunks = units(text)
        counts = [Counter(_terms(c.text)) for c in chunks]
        lengths = [c.total() for c in counts]
        mean = sum(lengths) / max(1, len(lengths)) or 1
        df = Counter(term for count in counts for term in count)
        idf = {t: math.log1p((len(chunks) - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        lists = defaultdict(bytearray)
        for i, (chunk, counts_i, n) in enumerate(zip(chunks, counts, lengths, strict=True)):
            norm = 1.2 * (0.25 + 0.75 * n / mean)
            for t, f in counts_i.items():
                lists[t].extend(POST.pack(i, chunk.size, idf[t] * f * 2.2 / (f + norm)))
        with self.snapshot():
            self.db.execute("DELETE FROM lexicon WHERE scope=?", (scope,))
            self.db.execute("DELETE FROM excerpts WHERE scope=?", (scope,))
            self.db.executemany(
                "INSERT INTO lexicon VALUES(?,?,?)", ((scope, k, v) for k, v in lists.items())
            )
            self.db.executemany(
                "INSERT INTO excerpts VALUES(?,?,?)",
                ((scope, i, c.text) for i, c in enumerate(chunks)),
            )

    def packet(self, scope, query, budget=4096):
        words = set(_terms(query))
        terms = tuple(sorted(words - STOP or words))
        if not terms or budget <= 0:
            return "", 0, 0
        scores, sizes = defaultdict(float), {}
        posting_bytes = 0
        # Read the lexicon and winning excerpts from one SQLite snapshot.
        with self.snapshot():
            for term in terms:
                row = self.db.execute(
                    "SELECT postings FROM lexicon WHERE scope=? AND term=?", (scope, term)
                ).fetchone()
                if row:
                    posting_bytes += len(row[0])
                    for idx, size, gain in POST.iter_unpack(row[0]):
                        sizes[idx] = size
                        scores[idx] += gain
            selected = []
            room = budget + 1
            for idx in sorted(scores, key=lambda i: (-scores[i], i)):
                if sizes[idx] <= room:
                    selected.append(idx)
                    room -= sizes[idx]
            parts = []
            for idx in sorted(selected):
                parts.append(
                    self.db.execute(
                        "SELECT excerpt FROM excerpts WHERE scope=? AND ordinal=?", (scope, idx)
                    ).fetchone()[0]
                )
            return "\n".join(parts), posting_bytes, sum(len(s.encode()) for s in parts)


def stats(records):
    def latency(key):
        values = sorted(r[key] for r in records)
        return {"median": median(values), "p95": values[math.ceil(0.95 * len(values)) - 1]}

    return dict(
        n=len(records),
        exact=sum(r["exact"] for r in records),
        source_bytes=sum(r["source_bytes"] for r in records),
        excerpt_payload_bytes=sum(r["excerpt_bytes"] for r in records),
        posting_payload_bytes=sum(r["posting_bytes"] for r in records),
        disk_ms=latency("disk_ms"),
        memory_ms=latency("memory_ms"),
    )


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = read_json(trial.OUT / "confirmation/plan.json")
    expected = {
        (r["dataset"], r["example"]): r["packet_sha"]
        for r in frozen["requests"]
        if r["arm"] == "anchor-4096-short"
    }
    cases, _ = trial.split("confirmation")
    groups = defaultdict(list)
    for c in cases:
        groups[id(c.units)].append(c)
    records, builds = [], []
    for batch in groups.values():
        source = "\n".join(dated(u) for u in batch[0].units)
        source_bytes = len(source.encode())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "projection.sqlite"
            with closing(sqlite3.connect(path)) as db:
                disk = DiskTurns(db)
                start = perf_counter()
                disk.replace("eligible", source)
                build_ms = (perf_counter() - start) * 1000
                start = perf_counter()
                mem = TurnIndex(source)
                memory_build_ms = (perf_counter() - start) * 1000
                builds.append(
                    dict(
                        family=batch[0].dataset,
                        source_bytes=source_bytes,
                        stored_bytes=path.stat().st_size,
                        disk_build_ms=build_ms,
                        memory_build_ms=memory_build_ms,
                    )
                )
                for c in batch:
                    start = perf_counter()
                    packet, posted, excerpt = disk.packet("eligible", c.query)
                    disk_ms = (perf_counter() - start) * 1000
                    start = perf_counter()
                    reference = mem.packet(c.query, expand=False)
                    memory_ms = (perf_counter() - start) * 1000
                    records.append(
                        dict(
                            dataset=c.dataset,
                            example=c.id,
                            exact=(
                                reference == packet and sha(packet) == expected[c.dataset, c.id]
                            ),
                            source_bytes=source_bytes,
                            returned_bytes=len(packet.encode()),
                            posting_bytes=posted,
                            excerpt_bytes=excerpt,
                            disk_ms=disk_ms,
                            memory_ms=memory_ms,
                        )
                    )
    if {(r["dataset"], r["example"]) for r in records} != set(expected):
        raise ValueError("Disk replay did not match the archived roster")
    result = dict(
        all=stats(records),
        above_256k=stats([r for r in records if r["source_bytes"] > 256 * 1024]),
        total_database_bytes=sum(b["stored_bytes"] for b in builds),
        source_projection_bytes=sum(b["source_bytes"] for b in builds),
        disk_build_ms=sum(b["disk_build_ms"] for b in builds),
        memory_build_ms=sum(b["memory_build_ms"] for b in builds),
    )
    campaign.write_json(OUT / "result.json", dict(summary=result, builds=builds, records=records))
    print(result)


if __name__ == "__main__":
    run()
