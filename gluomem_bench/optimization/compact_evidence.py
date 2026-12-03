"""Pack complete source turns and query-centered excerpts into one byte budget."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from math import log1p, sqrt
from typing import TYPE_CHECKING

from .multitask_search import BYTE_BUDGET, _History, _Request, _terms

if TYPE_CHECKING:
    from .multitask_data import MemorySample
    from .multitask_search import Program

_SPEAKER = re.compile(r"^[^\s:\n]+(?: [^\s:\n]+){0,3}: ")
_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class CompactEvidence:
    text: str
    bytes_used: int
    ids: tuple[str, ...]
    fragment_ids: tuple[str, ...]


def _rank(request: _Request, program: Program) -> list[tuple[int, float]]:
    hits = list(request.rank(program.window))
    if program.architecture == "fusion":
        fused: dict[int, float] = defaultdict(float)
        for ranking in (request.rank(0), hits):
            for rank, (index, _) in enumerate(ranking, start=1):
                fused[index] += 1 / (60 + rank)
        hits = sorted(fused.items(), key=lambda hit: (-hit[1], hit[0]))
    if program.pack == "density":
        hits.sort(key=lambda hit: (-hit[1] / sqrt(request.sizes[hit[0]]), hit[0]))
    return hits


def _regions(body: str) -> list[tuple[int, int]]:
    """Find sentences and overlapping word ranges inside long sentences."""
    regions = []
    start = 0
    for end in [*(match.start() for match in _BREAK.finditer(body)), len(body)]:
        sentence = body[start:end]
        if len(sentence) <= 200:
            if sentence.strip():
                regions.append((start, end))
        else:
            words = list(_WORD.finditer(sentence))
            for offset in range(0, len(words), 8):
                regions.append(
                    (
                        start + words[offset].start(),
                        start + words[min(offset + 15, len(words) - 1)].end(),
                    )
                )
        start = end
    return regions


def _excerpt(body: str, prefix: str, allowance: int, weights: dict[str, float]) -> str:
    marker = "..."
    room = allowance - len(prefix.encode("utf-8")) - 2 * len(marker)
    if room < 16:
        return ""
    regions = _regions(body)
    if not regions:
        return ""

    def relevance(region: tuple[int, int]) -> float:
        start, end = region
        return sum(weights.get(term, 0.0) for term in set(_terms(body[start:end])))

    start, end = max(regions, key=relevance)
    anchor = body[start:end]
    if len(anchor.encode("utf-8")) > room:
        matches = list(_WORD.finditer(anchor))
        best = max(
            matches,
            key=lambda word: sum(weights.get(term, 0.0) for term in _terms(word.group())),
        )
        start, end = start + best.start(), start + best.end()
    while start or end < len(body):
        left = start
        while left and body[left - 1].isspace():
            left -= 1
        while left and not body[left - 1].isspace():
            left -= 1
        right = end
        while right < len(body) and body[right].isspace():
            right += 1
        while right < len(body) and not body[right].isspace():
            right += 1
        for candidate_start, candidate_end in ((left, right), (start, right), (left, end)):
            if (candidate_start, candidate_end) != (start, end) and len(
                body[candidate_start:candidate_end].encode("utf-8")
            ) <= room:
                start, end = candidate_start, candidate_end
                break
        else:
            break
    excerpt = body[start:end].encode("utf-8")[:room].decode("utf-8", errors="ignore")
    before = marker + " " if start else ""
    after = marker if start + len(excerpt) < len(body) else ""
    return prefix + before + excerpt + after


def compact_packet(
    case: MemorySample, program: Program, *, budget_bytes: int = BYTE_BUDGET
) -> CompactEvidence:
    """Retrieve without inspecting annotations, reader prompts, or benchmark labels."""
    if budget_bytes < 0:
        raise ValueError("Byte budget must be nonnegative")
    if not budget_bytes:
        return CompactEvidence("", 0, (), ())

    from .multitask_live import dated_units

    units = dated_units(case)
    history = _History(units)
    request = _Request(case.query, history)
    ranker = history.ranker(0)
    weights = {
        term: log1p((ranker.count - count + 0.5) / (count + 0.5))
        for term in request.query
        if (count := len(ranker.postings.get(term, ())))
    }
    selected: dict[int, tuple[str, bool]] = {}
    remaining = budget_bytes
    for index, _ in _rank(request, program):
        if index in selected:
            continue
        if request.sizes[index] > budget_bytes:
            unit = units[index]
            allowance = min(remaining - 1, budget_bytes // 2) - 1
            prefix_end = len(f"[{unit.timestamp.date()}] ") if unit.timestamp else 0
            speaker = _SPEAKER.match(unit.text[prefix_end:])
            if speaker:
                prefix_end += speaker.end()
            text = _excerpt(unit.text[prefix_end:], unit.text[:prefix_end], allowance, weights)
            if text:
                selected[index] = (text, False)
                remaining -= len(text.encode("utf-8")) + 1
            continue
        if request.sizes[index] > remaining:
            continue
        neighbors = sorted(
            history.nearby(index, program.neighbors), key=lambda i: (abs(i - index), i)
        )
        for neighbor in neighbors:
            if neighbor not in selected and request.sizes[neighbor] <= remaining:
                selected[neighbor] = (units[neighbor].text, True)
                remaining -= request.sizes[neighbor]
        if not remaining:
            break

    ordered = sorted(selected)
    return CompactEvidence(
        "".join(selected[index][0] + "\n" for index in ordered),
        budget_bytes - remaining,
        tuple(units[index].id for index in ordered if selected[index][1]),
        tuple(units[index].id for index in ordered if not selected[index][1]),
    )
