"""Expand a whole-turn packet with evidence from the same local dialogue."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from .compact_evidence import _SPEAKER
from .multitask_live import dated_units
from .multitask_search import BYTE_BUDGET, RetrievedEvidence, _History, _Request, _terms

if TYPE_CHECKING:
    from .multitask_data import MemorySample
    from .multitask_search import Program

EXTRA_BYTES = 1024
_ANCHORS = 4
_RADIUS = 16
_STOP = frozenset(
    "about after also answer because been before did does doing from have into just like "
    "make more much only other please said should some than that their them then there "
    "these they thing think this time want were what when where which while will with "
    "would your".split()
)


def second_packet(case: MemorySample, program: Program) -> RetrievedEvidence:
    """Preserve the 2 KiB packet and add up to 1 KiB of complete source units."""
    units = dated_units(case)
    history = _History(units)
    request = _Request(case.query, history)
    baseline, used = request.pack(program, BYTE_BUDGET)
    original = RetrievedEvidence(baseline, used)
    if not baseline:
        return original

    speakers = tuple(_SPEAKER.match(unit.text) for unit in case.units)
    terms = tuple(
        {
            word
            for word in _terms(unit.text[speaker.end() if speaker else 0 :])
            if len(word) >= 4 and word not in _STOP
        }
        for unit, speaker in zip(case.units, speakers, strict=True)
    )
    frequencies = Counter(term for words in terms for term in words)
    query_terms = {
        term for term in request.query if 0 < frequencies[term] <= max(2, len(units) // 5)
    }
    selected_units = {id(unit) for unit in baseline}
    selected = {index for index, unit in enumerate(units) if id(unit) in selected_units}
    used_ids = {unit.id for unit in baseline}
    anchors = [
        index
        for index, _ in request.rank(0)
        if index in selected and units[index].session_id is not None and terms[index] & query_terms
    ][:_ANCHORS]

    candidates: dict[int, tuple[int, int, int, int]] = {}
    for rank, anchor in enumerate(anchors):
        local = history.nearby(anchor, _RADIUS)
        local_counts = Counter(term for index in local for term in terms[index])
        bridges = {
            term
            for term in terms[anchor] - query_terms
            if local_counts[term] >= 2 and frequencies[term] <= max(2, len(units) // 15)
        }
        for index in local:
            if units[index].id in used_ids:
                continue
            distance = abs(index - anchor)
            overlap = len(terms[index] & query_terms)
            linked = len(terms[index] & bridges)
            speaker, anchor_speaker = speakers[index], speakers[anchor]
            direct_reply = (
                index == anchor + 1
                and speaker is not None
                and anchor_speaker is not None
                and speaker.group().casefold() != anchor_speaker.group().casefold()
                and bool(terms[index])
            )
            if not (linked or direct_reply or (distance == 1 and overlap)):
                continue
            priority = (2 * overlap + linked + 2 * direct_reply, -rank, -distance, -index)
            candidates[index] = max(candidates.get(index, priority), priority)

    remaining = EXTRA_BYTES
    for index in sorted(candidates, key=candidates.__getitem__, reverse=True):
        cost = request.sizes[index]
        if units[index].id in used_ids or cost > remaining:
            continue
        remaining -= cost
        used_ids.add(units[index].id)
        selected.add(index)

    if remaining == EXTRA_BYTES:
        return original
    return RetrievedEvidence(
        tuple(units[index] for index in sorted(selected)),
        used + EXTRA_BYTES - remaining,
    )
