"""Measure embedded ingestion and active transcript projection scaling offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.search import transcript_index
from gluomem.search.sources import load_transcript_sources
from gluomem.search.transcript import _STOP, _WORDS, _packet, _units
from gluomem.storage.scope import MemoryScope
from gluomem.timeutil import now_utc_iso

OUT = Path(__file__).resolve().parent
SCOPE = MemoryScope("history-bench", "fixture", "admitted")
FOREIGN = MemoryScope("history-bench", "fixture", "foreign")
CFG = load_config(
    {
        "dspy.model": "deepseek-flash",
        "storage.backend": "sqlite",
        "write.source_first": True,
        "write.cognify.enabled": False,
    }
)
PARAGRAPH = (
    "The workshop received a maintenance notice for the south junction. "
    "Rina recorded the receipt with the operator and scheduled an inspection for Tuesday. "
    "A blue rack holds the spare conduit alongside the calibration equipment. "
    "The team noted the reading, compared the meter with last week's log, and left the route "
    "open until the next handoff. Both staff members signed the handoff checklist."
)


def open_client(path):
    return EmbeddedMemoryClient.open(
        path, cfg=CFG, embedder=MockEmbedder(dim=32), reranker=None, extractors=None
    )


def write(client, event, text, *, scope=SCOPE, revision=1, review=False):
    return client.ingest_event(
        scope=scope,
        event_id=event,
        revision=revision,
        source_ref=f"{event}:r{revision}",
        source_type="chat_turn",
        require_review=review,
        messages=[{"message_id": event, "role": "user", "content": text}],
    )


def elapsed(start):
    return (perf_counter() - start) * 1000


def stats(values):
    ordered = sorted(values)
    return {"median": median(ordered), "p95": ordered[math.ceil(len(ordered) * 0.95) - 1]}


def sizes(client, path):
    client.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return path.stat().st_size


def reference_units(client, ids):
    units = []
    for offset in range(0, len(ids), 256):
        batch = ids[offset : offset + 256]
        sources = load_transcript_sources(
            client.db.backend, batch, scope=SCOPE, now_key=now_utc_iso(), complete=False
        )
        units.extend(
            unit
            for event in batch
            for source in sources.get(event, ())
            for unit in _units(source.verbatim_span)
        )
    return units


class Prebuilt:
    """Independent in-memory BM25 term lists with precomputed term weights."""

    def __init__(self, units):
        self.units = units
        self.sizes = [len(unit.encode()) + 1 for unit in units]
        counts = [Counter(_WORDS.findall(unit.casefold())) for unit in units]
        mean = fmean(c.total() for c in counts) or 1
        document_frequency = Counter(term for count in counts for term in count)
        self.postings = defaultdict(list)
        for i, count in enumerate(counts):
            norm = 1.2 * (0.25 + 0.75 * count.total() / mean)
            for term, f in count.items():
                df = document_frequency[term]
                idf = math.log1p((len(units) - df + 0.5) / (df + 0.5))
                self.postings[term].append((i, idf * f * 2.2 / (f + norm)))

    def packet(self, query, budget=4096):
        terms = set(_WORDS.findall(query.casefold()))
        scores = defaultdict(float)
        for term in sorted(terms - _STOP or terms):
            for i, score in self.postings.get(term, ()):
                scores[i] += score
        room = budget + 1
        selected = []
        for i in sorted(scores, key=lambda i: (-scores[i], i)):
            if self.sizes[i] <= room:
                room -= self.sizes[i]
                selected.append(i)
        return "\n".join(self.units[i] for i in sorted(selected))


def run_size(path, n, repeats):
    ids = []
    source_bytes = 0
    with open_client(path) as client:
        start = perf_counter()
        for i in range(n):
            clue = ("moss", "marble", "tin", "ash", "wool", "alder", "larch")[i % 7]
            text = (
                f"[2025-01-{i % 28 + 1:02d}] Rina: Work order ticket{i:06d} concerns {clue}. "
                f"{PARAGRAPH}\n[2025-01-{i % 28 + 1:02d}] Lee: "
                "The north maintenance rota lists the relay part. Ζώνη Μаяк žeton."
            )
            receipt = write(client, f"event-{i}", text)
            ids.append(receipt.source_event_row_id)
            source_bytes += len(text.encode())
        ingest_ms = elapsed(start)
        secret = write(client, "foreign", "restricted marker forbiddenword", scope=FOREIGN)
        draft = write(client, "draft", "draft marker forbiddenword", review=True)
        ids.extend((secret.source_event_row_id, draft.source_event_row_id))
        baseline_bytes = sizes(client, path)
        start = perf_counter()
        client.replace_transcript_index("history", source_event_row_ids=ids, scope=SCOPE)
        build_ms = elapsed(start)
        indexed_bytes = sizes(client, path)
        start = perf_counter()
        units = reference_units(client, ids)
        source_verification_ms = elapsed(start)
        start = perf_counter()
        reference = Prebuilt(units)
        prebuilt_ms = elapsed(start)

    queries = (
        ("rare-head", "ticket000000", 4096),
        ("rare-tail", f"ticket{n - 1:06d}", 4096),
        ("common", "maintenance north", 4096),
        ("medium", "alder", 4096),
        ("unicode", "žeton", 1024),
        ("miss", "unmatched forbiddenword", 4096),
    )
    records = {}
    for label, query, cap in queries:
        start = perf_counter()
        expected = _packet(query, units, cap)
        full_scan_ms = elapsed(start)
        reopen_times, warm_times, memory_times = [], [], []
        for _ in range(repeats):
            start = perf_counter()
            with open_client(path) as client:
                assert (
                    client.recall_indexed_transcript("history", query, scope=SCOPE, max_bytes=cap)
                    == expected
                )
                reopen_times.append(elapsed(start))
                start = perf_counter()
                assert (
                    client.recall_indexed_transcript("history", query, scope=SCOPE, max_bytes=cap)
                    == expected
                )
                warm_times.append(elapsed(start))
            start = perf_counter()
            assert reference.packet(query, cap) == expected
            memory_times.append(elapsed(start))
        records[label] = {
            "reopen_ms": stats(reopen_times),
            "warm_ms": stats(warm_times),
            "prebuilt_reference_ms": stats(memory_times),
            "full_scan_reference_ms": full_scan_ms,
            "exact_checks": repeats * 3,
            "packet_bytes": len(expected.encode()),
        }
    with open_client(path) as client:
        start = perf_counter()
        new = write(client, "event-0", "The revised record uses revisionmarker.", revision=2)
        client.retract_source("event-1:r1", scope=SCOPE)
        mutation_ms = elapsed(start)
        live_units = reference_units(client, ids)
        mutation_queries = ("ticket000000", "ticket000001", "maintenance north", "revisionmarker")
        read_times = []
        for query in mutation_queries:
            expected = _packet(query, live_units, 4096)
            start = perf_counter()
            assert client.recall_indexed_transcript("history", query, scope=SCOPE) == expected
            read_times.append(elapsed(start))
        start = perf_counter()
        ids.append(new.source_event_row_id)
        client.replace_transcript_index("history", source_event_row_ids=ids, scope=SCOPE)
        rebuild_ms = elapsed(start)
        assert client.recall_indexed_transcript("history", "revisionmarker", scope=SCOPE) == (
            "The revised record uses revisionmarker."
        )
    return {
        "admitted_events": n,
        "units": len(units),
        "source_bytes": source_bytes,
        "ingest_ms": ingest_ms,
        "baseline_db_bytes": baseline_bytes,
        "indexed_db_bytes": indexed_bytes,
        "marginal_index_bytes": indexed_bytes - baseline_bytes,
        "build_ms": build_ms,
        "verified_reference_load_ms": source_verification_ms,
        "prebuilt_reference_build_ms": prebuilt_ms,
        "queries": records,
        "revision_and_withdrawal_ms": mutation_ms,
        "after_mutation_read_ms": stats(read_times),
        "mutation_exact_checks": len(mutation_queries) + 1,
        "rebuild_ms": rebuild_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[256, 4096, 16384])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=OUT / "result.json")
    args = parser.parse_args()
    result = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "index_source_sha256": hashlib.sha256(
            Path(transcript_index.__file__).read_bytes()
        ).hexdigest(),
        "local_only": True,
        "repeats": args.repeats,
        "sizes": [],
    }
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        for n in args.sizes:
            result["sizes"].append(run_size(Path(work) / f"size-{n}.mind", n, args.repeats))
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(f"Completed {n:,} embedded events", flush=True)


if __name__ == "__main__":
    main()
