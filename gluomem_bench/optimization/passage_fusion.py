"""Local fusion of complementary transcript and source-unit candidate rankings."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
from math import sqrt
from typing import NamedTuple

from . import scaled_rank
from .conversation_transfer import STOP, TurnIndex
from .multitask_search import _terms


class Passage(NamedTuple):
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Policy:
    turn_weight: float
    offset: int = 10
    depth: int = 64


def _spans(source, texts):
    cursor = 0
    for text in texts:
        start = source.find(text, cursor)
        if start < 0:
            raise ValueError("Passage cannot be aligned to its eligible source")
        cursor = start + len(text)
        yield Passage(start, cursor, text)


def pack(ranks, policy, budget=4096):
    scores = defaultdict(float)
    for ranking, weight in zip(ranks, (policy.turn_weight, 1 - policy.turn_weight), strict=True):
        if weight:
            for rank, passage in enumerate(islice(ranking, policy.depth), 1):
                scores[passage] += weight / (policy.offset + rank)

    chosen = []
    used = 0
    seen = set()
    for passage in sorted(scores, key=lambda p: (-scores[p], p.start, p.end)):
        start, end, text = passage
        size = len(text.encode("utf-8")) + bool(chosen)
        if size + used > budget or text in seen:
            continue
        if any(min(end, p.end) > max(start, p.start) for p in chosen):
            continue
        chosen.append(passage)
        seen.add(text)
        used += size
    return "\n".join(p.text for p in sorted(chosen))


class FusionIndex:
    def __init__(self, units, queries):
        dated = scaled_rank._dated(units)
        source = "\n".join(unit.text for unit in dated)
        self.turns = TurnIndex(source)
        self.turn_spans = tuple(_spans(source, (unit.text for unit in self.turns.units)))
        self.char_spans = tuple(_spans(source, (unit.text for unit in dated)))
        self.history = scaled_rank._History.build(dated)
        self.char_ranks = scaled_rank._rank_group(self.history, tuple(queries), ("char",))

    def ranks(self, query):
        words = set(_terms(query.casefold()))
        turn = sorted(self.turns.ranker.rank(tuple(sorted(words - STOP or words))),
                      key=lambda hit: (-hit[1], hit[0]))
        hits = self.char_ranks[query]["char"].hits()
        char = sorted(hits, key=lambda hit: (-hit[1] / sqrt(self.history.sizes[hit[0]]), hit[0]))
        return (
            tuple(self.turn_spans[index] for index, _ in islice(turn, 64)),
            tuple(self.char_spans[index] for index, _ in islice(char, 64)),
        )

    def controls(self, query):
        char = self.char_ranks[query]["char"]
        policy = scaled_rank.BASE | {"ranker": "char", "pack": "density"}
        return (
            self.turns.packet(query, expand=False),
            scaled_rank._pack(self.history, (char,), policy).text,
        )
