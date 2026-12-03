"""Executable bounded formulas over lexical score and packing features."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING

import numpy as np

from .multitask_search import RetrievedEvidence
from .scaled_rank import BASE, BYTE_BUDGET, RankCache, _History

if TYPE_CHECKING:
    from .multitask_data import MemorySample

CHANNELS = ("word", "char", "phrase", "window1", "window2")
RANK_FIELDS = (*CHANNELS, "agreement")
SPACE = {
    **dict.fromkeys((*RANK_FIELDS, "pack_size"), (-1, 0, 1)),
    "pack_repetition": (0, 1, 2),
}
SEED = {field: int(field == "word") for field in SPACE}
CHANNEL_LIMIT = 64


@dataclass(frozen=True, slots=True)
class _Row:
    history: _History
    candidates: np.ndarray
    rank_features: np.ndarray
    lengths: np.ndarray
    size_penalty: np.ndarray
    sessions: np.ndarray


def _features(case: MemorySample, index: RankCache) -> _Row:
    channels = []
    for channel in CHANNELS:
        history, (ranking,) = index._lookup(case, {**BASE, "ranker": channel})
        channels.append(tuple(islice(ranking.hits(), CHANNEL_LIMIT)))
    candidates = np.asarray(sorted({hit for rows in channels for hit, _ in rows}), dtype=np.int32)
    features = np.zeros((len(RANK_FIELDS), len(candidates)), dtype=np.float32)
    for column, results in enumerate(channels):
        if not results:
            continue
        top = results[0][1]
        for rank, (hit, score) in enumerate(results, 1):
            features[column, np.searchsorted(candidates, hit)] = 0.6 * score / top + 3.2 / (
                rank + 7
            )
    features[-1] = np.minimum(features[0], features[1])
    lengths = np.asarray([history.sizes[hit] for hit in candidates], dtype=np.int32)
    penalty = np.minimum(np.log1p(lengths) / np.log1p(BYTE_BUDGET), 1).astype(np.float32)
    sessions = np.asarray([history.sessions[hit] for hit in candidates], dtype=np.int32)
    return _Row(history, candidates, features, lengths, penalty, sessions)


class SymbolicFormula:
    """Compiled coefficients for label-free retrieval and fixed-byte greedy packing."""

    def __init__(self, coefficients: dict[str, int]):
        if coefficients.keys() != SPACE.keys() or any(
            type(value) is not int or value not in SPACE[name]
            for name, value in coefficients.items()
        ):
            raise ValueError("Coefficient vector is outside the frozen domain")
        self.weights = np.asarray([coefficients[name] for name in RANK_FIELDS], dtype=np.float32)
        self.size_weight = np.float32(-0.24 * coefficients["pack_size"])
        self.session_weight = np.float32(-0.18 * coefficients["pack_repetition"])
        self.repetition = np.log1p(np.arange(CHANNEL_LIMIT * len(CHANNELS))) / np.log1p(
            CHANNEL_LIMIT * len(CHANNELS)
        )

    def _orders(self, row: _Row) -> tuple[np.ndarray, np.ndarray]:
        scores = np.einsum("i,ij->j", self.weights, row.rank_features)
        rank = np.argsort(-scores, kind="stable")
        if self.size_weight == 0 and self.session_weight == 0:
            return rank, rank
        packing = scores + self.size_weight * row.size_penalty
        if self.session_weight != 0:
            count: dict[int, int] = {}
            for offset in rank:
                session = int(row.sessions[offset])
                previous = count.get(session, 0)
                packing[offset] += self.session_weight * self.repetition[previous]
                count[session] = previous + 1
        return rank, np.argsort(-packing, kind="stable")


class FormulaIndex:
    """Shared shortlist features for scoring candidate formulas without source labels."""

    def __init__(self, cases: Iterable[MemorySample], lexical: RankCache | None = None):
        rows = tuple(cases)
        cache = lexical if lexical is not None else RankCache(rows)
        self._rows = {(id(row.units), row.query): _features(row, cache) for row in rows}

    def retrieve(
        self, case: MemorySample, formula: SymbolicFormula, *, rank_cap: int = 20
    ) -> tuple[tuple[str, ...], RetrievedEvidence]:
        row = self._rows[id(case.units), case.query]
        rank, packing = formula._orders(row)
        shortlisted = tuple(row.history.units[hit].id for hit in row.candidates[rank[:rank_cap]])
        selected = []
        used = 0
        for offset in packing:
            length = int(row.lengths[offset])
            if used + length <= BYTE_BUDGET:
                selected.append(row.candidates[offset])
                used += length
            if used + row.history.min_size > BYTE_BUDGET:
                break
        packet = RetrievedEvidence(tuple(row.history.units[hit] for hit in sorted(selected)), used)
        return shortlisted, packet
