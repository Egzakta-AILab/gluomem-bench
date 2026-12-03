"""Standalone compact candidate retained for exact benchmark reproduction."""

import re
from math import sqrt

from gluomem.search.sources import load_transcript_sources
from gluomem.search.transcript import _bounded, _projection_units, _validate_request
from gluomem.search.transcript_index import _read_snapshot
from gluomem.search.transcript_passages import _character_scores, _verified_native
from gluomem.storage.scope import MemoryScope
from gluomem.timeutil import now_utc_iso, utc_key

_SENTENCE_BREAK = re.compile(r"(?<=[.!?…。！？])\s+|\n+")
_FACET_BYTES = 384
_NEIGHBOR_BYTES = 160
_NATIVE_BOOST = 1.2


def _compact_packet(query, units, room, native):
    facets = []
    origins = []
    for unit_id, unit in enumerate(units):
        for sentence in _SENTENCE_BREAK.split(unit):
            pieces = list(_bounded(sentence.strip(), _FACET_BYTES))
            facets.extend(pieces)
            origins.extend([unit_id] * len(pieces))
    scores = _character_scores(query, facets)
    sizes = [len(facet.encode()) + 1 for facet in facets]
    quotes = tuple(source.verbatim_span for source, _ in native)
    for index in scores:
        if any(facets[index] in quote for quote in quotes):
            scores[index] *= _NATIVE_BOOST
    ranking = sorted(scores, key=lambda i: (-scores[i] / sqrt(sizes[i]), i))
    selected = set()
    used = set()
    deferred = []

    def add(index):
        nonlocal room
        if facets[index] in used or sizes[index] > room:
            return False
        selected.add(index)
        used.add(facets[index])
        room -= sizes[index]
        return True

    covered = set()
    for index in ranking:
        origin = origins[index]
        if origin in covered:
            deferred.append(index)
        elif add(index):
            covered.add(origin)
            if len(covered) <= 3 and index and origins[index - 1] == origin:
                if sizes[index - 1] <= _NEIGHBOR_BYTES:
                    add(index - 1)
    for index in deferred:
        add(index)
    return "".join(f"{facets[i]}\n" for i in sorted(selected))


def recall_compact(
    client,
    query,
    *,
    source_event_row_ids,
    scope,
    join_pages=False,
    max_bytes=4096,
    now_iso=None,
    include_native=True,
):
    """Project live verified transcript evidence and run the frozen candidate locally."""
    if not isinstance(scope, MemoryScope):
        raise ValueError("Transcript recall requires an explicit MemoryScope")
    event_rows = tuple(source_event_row_ids)
    _validate_request(event_rows, max_bytes)
    backend = client.db.backend
    if backend.dialect != "sqlite":
        raise ValueError("Compact passage research requires embedded SQLite")
    if not max_bytes or not event_rows or not query.strip():
        return ""
    with _read_snapshot(backend):
        now = now_utc_iso()
        if now_iso is not None:
            now = max(now, utc_key(now_iso))
        evidence = load_transcript_sources(
            backend, event_rows, scope=scope, now_key=now, complete=join_pages
        )
        units = _projection_units(event_rows, evidence, join_pages=join_pages)
        native = []
        if include_native and units:
            native = _verified_native(
                client.recall(query, now_iso=now_iso, include_sources=True, scope=scope),
                evidence,
            )
        return _compact_packet(query, units, max_bytes, native)
