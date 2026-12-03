"""A history-only index for the frozen character BM25 and density packet policy."""

from __future__ import annotations

import math
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable
from statistics import fmean
from sys import getsizeof
from typing import TYPE_CHECKING

from .multitask_search import RetrievedEvidence, _terms
from .scaled_rank import _char_counts, _dated, _History, _pack, _Ranking, _word_counts

if TYPE_CHECKING:
    from .multitask_data import ContextUnit

CHAR_DENSITY = {"ranker": "char", "fusion": "rrf60", "depth": 0, "pack": "density", "neighbors": 0}


class CharacterHistoryIndex:
    """Build exact BM25 contributions from the history, before queries arrive.

    The caller supplies a single already eligible chronological history. Construct
    a new index after the source, temporal eligibility or authorization changes.
    The index stores no queries or query results.
    """

    def __init__(self, units: tuple[ContextUnit, ...]):
        self._history = _History.build(_dated(units))
        postings: dict[str, tuple[array, array]] = {}
        lengths = []
        for index, unit in enumerate(self._history.units):
            grams: Counter[str] = Counter()
            for word, frequency in _word_counts(unit.text).items():
                for gram, count in _char_counts(word).items():
                    grams[gram] += count * frequency
            lengths.append(grams.total())
            for gram, count in grams.items():
                entry = postings.get(gram)
                if entry is None:
                    entry = postings[gram] = (array("I"), array("I"))
                entry[0].append(index)
                entry[1].append(count)

        mean = fmean(lengths) if lengths else 1
        normalizers = tuple(1.2 * (0.25 + 0.75 * size / (mean or 1)) for size in lengths)
        for gram, (indices, counts) in postings.items():
            idf = math.log1p((len(lengths) - len(indices) + 0.5) / (len(indices) + 0.5))
            weights = array(
                "d",
                (
                    idf * count * 2.2 / (count + normalizers[index])
                    for index, count in zip(indices, counts, strict=True)
                ),
            )
            postings[gram] = indices, weights
        self._postings = postings

    def packet(self, query: str) -> RetrievedEvidence:
        grams = sorted({gram for word in set(_terms(query)) for gram in _char_counts(word)})
        scores: dict[int, float] = defaultdict(float)
        for gram in grams:
            entry = self._postings.get(gram)
            if entry is not None:
                for index, score in zip(*entry, strict=True):
                    scores[index] += score
        ranking = _Ranking.from_hits(sorted(scores.items(), key=lambda hit: (-hit[1], hit[0])))
        return _pack(self._history, (ranking,), CHAR_DENSITY)

    def packets(self, queries: Iterable[str]) -> tuple[RetrievedEvidence, ...]:
        return tuple(self.packet(query) for query in queries)

    def retained_posting_bytes(self) -> int:
        """Estimate retained Python storage for the posting map and arrays."""
        return getsizeof(self._postings) + sum(
            getsizeof(gram) + getsizeof(entry) + sum(map(getsizeof, entry))
            for gram, entry in self._postings.items()
        )
