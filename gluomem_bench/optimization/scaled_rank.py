"""Executable lexical rank and pack policies for a fixed evidence budget."""

from __future__ import annotations

import math
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import islice
from statistics import fmean
from typing import TYPE_CHECKING

from .multitask_search import RetrievedEvidence, _terms, retrieve

if TYPE_CHECKING:
    from .multitask_data import ContextUnit, MemorySample


BYTE_BUDGET = 4096
SPACE = {
    "ranker": [
        "word",
        "char",
        "phrase",
        "window1",
        "window2",
        "word_char",
        "word_phrase",
        "word_window",
        "all",
    ],
    "fusion": ["rrf10", "rrf60", "weighted", "max"],
    "depth": [0, 24, 64, 160, 400],
    "pack": ["rank", "density", "diverse", "diverse_density"],
    "neighbors": [0, 1, 2],
}
BASE = {"ranker": "word", "fusion": "rrf60", "depth": 0, "pack": "rank", "neighbors": 0}

_CHANNELS = {
    "word": ("word",),
    "char": ("char",),
    "phrase": ("phrase",),
    "window1": ("window1",),
    "window2": ("window2",),
    "word_char": ("word", "char"),
    "word_phrase": ("word", "phrase"),
    "word_window": ("word", "window2"),
    "all": ("word", "char", "phrase", "window2"),
}


def _validate(policy: Mapping) -> None:
    if policy.keys() != SPACE.keys() or any(
        not any(type(value) is type(choice) and value == choice for choice in SPACE[key])
        for key, value in policy.items()
    ):
        raise ValueError("Rank and pack policy is outside the executable search space")


def _dated(units: tuple[ContextUnit, ...]) -> tuple[ContextUnit, ...]:
    return tuple(
        replace(unit, text=f"[{unit.timestamp.date()}] {unit.text}") if unit.timestamp else unit
        for unit in units
    )


@lru_cache(maxsize=8192)
def _word_counts(text: str) -> Counter:
    return Counter(_terms(text))


@lru_cache(maxsize=16384)
def _char_counts(word: str) -> Counter:
    bounded = f" {word} "
    return Counter(
        bounded[i : i + width] for width in (3, 4) for i in range(len(bounded) - width + 1)
    )


def _phrases(words: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{left} {right}" for left, right in zip(words, words[1:], strict=False))


@dataclass(frozen=True)
class _Ranking:
    indices: array
    scores: array

    @classmethod
    def from_hits(cls, hits: Iterable[tuple[int, float]]) -> _Ranking:
        indices = array("I")
        scores = array("d")
        for index, score in hits:
            indices.append(index)
            scores.append(score)
        return cls(indices, scores)

    def hits(self):
        return zip(self.indices, self.scores, strict=True)


@dataclass(frozen=True)
class _History:
    units: tuple[ContextUnit, ...]
    sizes: tuple[int, ...]
    sessions: tuple[int, ...]
    min_size: int

    @classmethod
    def build(cls, units: tuple[ContextUnit, ...]) -> _History:
        sessions = {}
        sizes = tuple(len(unit.text.encode("utf-8")) + 1 for unit in units)
        return cls(
            units,
            sizes,
            tuple(sessions.setdefault(unit.session_id, len(sessions)) for unit in units),
            min(sizes, default=0),
        )

    def nearby(self, index: int, radius: int):
        session = self.sessions[index]
        start = end = index
        while start > max(0, index - radius) and self.sessions[start - 1] == session:
            start -= 1
        limit = min(len(self.units) - 1, index + radius)
        while end < limit and self.sessions[end + 1] == session:
            end += 1
        return range(start, end + 1)


class _QueryIndex:
    """BM25 built over full documents with postings only for requested terms."""

    def __init__(self, lengths, documents):
        self.count = len(lengths)
        mean = fmean(lengths) if lengths else 1
        self.normalizers = tuple(1.2 * (0.25 + 0.75 * length / (mean or 1)) for length in lengths)
        self.postings = defaultdict(list)
        for index, document in enumerate(documents):
            for term, count in document.items():
                self.postings[term].append((index, count))

    def rank(self, terms) -> _Ranking:
        scores = defaultdict(float)
        for term in terms:
            entries = self.postings.get(term, ())
            idf = math.log1p((self.count - len(entries) + 0.5) / (len(entries) + 0.5))
            for index, count in entries:
                scores[index] += idf * count * 2.2 / (count + self.normalizers[index])
        return _Ranking.from_hits(sorted(scores.items(), key=lambda hit: (-hit[1], hit[0])))


def _window_docs(history, lengths, documents, radius):
    window_lengths = []
    window_docs = []
    for index in range(len(documents)):
        merged = Counter()
        neighbors = history.nearby(index, radius)
        for neighbor in neighbors:
            merged.update(documents[neighbor])
        window_docs.append(merged)
        window_lengths.append(sum(lengths[neighbor] for neighbor in neighbors))
    return window_lengths, window_docs


def _char_docs(documents, vocabulary):
    restricted_words = {}
    for document in documents:
        length = 0
        selected = Counter()
        for word, frequency in document.items():
            cached = restricted_words.get(word)
            if cached is None:
                chars = _char_counts(word)
                cached = (
                    chars.total(),
                    tuple((gram, count) for gram, count in chars.items() if gram in vocabulary),
                )
                restricted_words[word] = cached
            size, matching = cached
            length += size * frequency
            for gram, count in matching:
                selected[gram] += count * frequency
        yield length, selected


def _phrase_docs(units, vocabulary):
    for unit in units:
        words = _terms(unit.text)
        selected = Counter()
        for left, right in zip(words, words[1:], strict=False):
            pair = f"{left} {right}"
            if pair in vocabulary:
                selected[pair] += 1
        yield max(0, len(words) - 1), selected


def _rank_group(history, queries, channels):
    word_terms = {query: tuple(sorted(set(_terms(query)))) for query in queries}
    word_vocabulary = {term for terms in word_terms.values() for term in terms}
    words = tuple(_word_counts(unit.text) for unit in history.units)
    lengths = tuple(doc.total() for doc in words)
    restricted = tuple(
        {term: doc[term] for term in word_vocabulary.intersection(doc)} for doc in words
    )
    results = {query: {} for query in queries}
    for channel in channels:
        terms = word_terms
        if channel == "word":
            index = _QueryIndex(lengths, restricted)
        elif channel.startswith("window"):
            index = _QueryIndex(*_window_docs(history, lengths, restricted, int(channel[-1])))
        else:
            if channel == "char":
                terms = {
                    query: tuple(sorted({gram for word in tokens for gram in _char_counts(word)}))
                    for query, tokens in word_terms.items()
                }
                docs = _char_docs
                source = words
            else:
                terms = {query: tuple(sorted(set(_phrases(_terms(query))))) for query in queries}
                docs = _phrase_docs
                source = history.units
            vocabulary = {term for grams in terms.values() for term in grams}
            rows = tuple(docs(source, vocabulary))
            index = _QueryIndex(*(zip(*rows, strict=True) if rows else ((), ())))
        for query in queries:
            results[query][channel] = index.rank(terms[query])
    return results


def _fuse(rankings, method, depth):
    scores = defaultdict(float)
    offset = int(method[3:]) if method.startswith("rrf") else 0
    for channel, ranking in enumerate(rankings):
        if not ranking.indices:
            continue
        best = ranking.scores[0]
        for rank, (index, score) in enumerate(ranking.hits(), 1):
            if depth and rank > depth:
                break
            if method == "max":
                scores[index] = max(scores[index], score / best)
            elif method == "weighted":
                scores[index] += (2 if channel == 0 else 1) * score / best
            else:
                scores[index] += 1 / (offset + rank)
    return sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))


def _candidate_hits(rankings, policy):
    depth = policy["depth"]
    if len(rankings) > 1:
        hits = iter(_fuse(rankings, policy["fusion"], depth))
    else:
        hits = rankings[0].hits()
    return islice(hits, depth) if depth else hits


def _pack(history, rankings, policy):
    hits = _candidate_hits(rankings, policy)
    ordering = policy["pack"]
    if ordering != "rank":
        candidates = []
        for index, score in hits:
            if "density" in ordering:
                score /= math.sqrt(history.sizes[index])
            candidates.append((index, score))
        candidates.sort(key=lambda hit: (-hit[1], hit[0]))
        if ordering.startswith("diverse"):
            visits = Counter()
            tiers = defaultdict(list)
            for index, score in candidates:
                source = history.sessions[index]
                tiers[visits[source]].append((index, score))
                visits[source] += 1
            hits = (hit for tier in sorted(tiers) for hit in tiers[tier])
        else:
            hits = candidates

    selected = set()
    used = 0
    radius = policy["neighbors"]
    for index, _ in hits:
        if index in selected or used + history.sizes[index] > BYTE_BUDGET:
            continue
        neighbors = (
            sorted(history.nearby(index, radius), key=lambda other: (abs(other - index), other))
            if radius
            else (index,)
        )
        for neighbor in neighbors:
            if neighbor not in selected and used + history.sizes[neighbor] <= BYTE_BUDGET:
                selected.add(neighbor)
                used += history.sizes[neighbor]
        if used + history.min_size > BYTE_BUDGET:
            break
    return RetrievedEvidence(tuple(history.units[index] for index in sorted(selected)), used)


class RankCache:
    """Store compact ranks and packing metadata, sharing indexes across source histories."""

    def __init__(self, cases: Iterable[MemorySample]):
        by_history = defaultdict(list)
        for case in cases:
            by_history[id(case.units)].append(case)

        self._entries = {}
        for rows in by_history.values():
            units = rows[0].units
            history = _History.build(_dated(units))
            queries = tuple(dict.fromkeys(case.query for case in rows))
            ranks = _rank_group(history, queries, ("word", "char", "phrase", "window1", "window2"))
            for query in queries:
                self._entries[id(units), query] = units, history, ranks[query]

    def packet(self, case: MemorySample, policy: Mapping) -> RetrievedEvidence:
        history, rankings = self._lookup(case, policy)
        return _pack(history, rankings, policy)

    def candidate_ids(
        self, case: MemorySample, policy: Mapping, limit: int | None = None
    ) -> tuple[str, ...]:
        """Inspect candidates in retrieval order before packing and neighbor expansion."""
        history, rankings = self._lookup(case, policy)
        hits = _candidate_hits(rankings, policy)
        return tuple(history.units[index].id for index, _ in islice(hits, limit))

    def _lookup(self, case, policy):
        _validate(policy)
        _, history, ranks = self._entries[id(case.units), case.query]
        rankings = tuple(ranks[channel] for channel in _CHANNELS[policy["ranker"]])
        return history, rankings


def packet(case: MemorySample, policy: Mapping) -> RetrievedEvidence:
    """Retrieve using only the request and its source-eligible chronological history."""
    _validate(policy)
    units = _dated(case.units)
    if policy == BASE:
        return retrieve(case.query, units, budget_bytes=BYTE_BUDGET)
    history = _History.build(units)
    channels = _CHANNELS[policy["ranker"]]
    ranks = _rank_group(history, (case.query,), channels)[case.query]
    return _pack(history, tuple(ranks[channel] for channel in channels), policy)
