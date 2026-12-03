"""Search provenance-preserving passage selection over public memory histories."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from heapq import nlargest
from math import sqrt

from . import scaled_rank as rank
from .conversation_transfer import STOP, TurnIndex, date_mentions
from .multitask_search import _terms

SPACE = {
    "ranker": ("char", "lexical", "context", "hybrid"),
    "depth": (32, 96),
    "pack": ("rank", "density", "coverage"),
    "neighbors": (0, 1, 2),
    "diversity": (0, 25, 55),
}
BASE = {"ranker": "char", "depth": 96, "pack": "density", "neighbors": 0, "diversity": 0}
BUDGET = 4096
CHAR = rank.BASE | {"ranker": "char", "pack": "density"}
CHANNEL_WEIGHTS = {
    "char": {"char": 1},
    "lexical": {"word": 2, "phrase": 1},
    "context": {"window1": 2, "word": 1},
    "hybrid": {"char": 2, "window1": 1, "phrase": 1, "word": 1},
}


@lru_cache(maxsize=8192)
def content_words(text):
    return frozenset(_terms(text)) - STOP


@dataclass(slots=True)
class Prepared:
    ranks: dict
    passages: dict
    controls: dict

    def packet(self, policy):
        kind = policy["ranker"]
        depth = policy["depth"]
        chosen, texts, covered = set(), set(), set()
        sources = Counter()
        used = 0
        hits = self.ranks[kind][:depth]
        for radius, _score, index in self._ranked(hits, policy, covered, sources):
            if index in chosen:
                continue
            passage = self.passages[index]
            additions = [i for i in passage[2][radius] if i not in chosen]
            additions = [i for i in additions if self.passages[i][0] not in texts]
            size = sum(self.passages[i][1] for i in additions)
            if not additions or used + size > BUDGET + 1:
                continue
            used += size
            chosen.update(additions)
            texts.update(self.passages[i][0] for i in additions)
            for i in additions:
                covered.update(self.passages[i][3])
                sources[self.passages[i][4]] += 1
        return "\n".join(self.passages[i][0] for i in sorted(chosen))

    def _ranked(self, hits, policy, covered, sources):
        radius, pack = policy["neighbors"], policy["pack"]
        diversity = policy["diversity"] / 100
        candidates = []
        for index, score in hits:
            _, _, windows, terms, source = self.passages[index]
            size = sum(self.passages[i][1] for i in windows[radius])
            score /= sqrt(size) if pack != "rank" else 1
            candidates.append((index, score, terms, source))
        if pack != "coverage" and not diversity:
            for index, score, _, _ in sorted(candidates, key=lambda row: (-row[1], row[0])):
                yield radius, score, index
            return
        while candidates:

            def utility(row):
                index, score, terms, source = row
                novelty = len(terms - covered) / max(len(terms), 1) if pack == "coverage" else 0
                return score * (1 + novelty) / (1 + diversity * sources[source]), -index

            item = max(candidates, key=utility)
            candidates.remove(item)
            yield radius, item[1], item[0]


def prepare_history(cases):
    units = rank._dated(cases[0].units)
    history = rank._History.build(units)
    turns = TurnIndex("\n".join(unit.text for unit in units))
    queries = tuple(dict.fromkeys(case.query for case in cases))
    channels = ("char", "word", "phrase", "window1")
    for offset in range(0, len(queries), 32):
        rankings = rank._rank_group(history, queries[offset : offset + 32], channels)
        for query, ranked in rankings.items():
            controls = {
                "char_density": rank._pack(history, (ranked["char"],), CHAR).text,
                "best_turns": turns.packet(query, expand=False),
            }
            words = content_words(query)
            dates = date_mentions(query)
            candidates = {}
            for kind, weights in CHANNEL_WEIGHTS.items():
                scores = defaultdict(float)
                for channel, weight in weights.items():
                    hits = ranked[channel].hits()
                    for position, (index, score) in enumerate(hits, 1):
                        if position > 160:
                            break
                        scores[index] += weight * (score if kind == "char" else 1 / (30 + position))
                for index in scores:
                    time = units[index].timestamp
                    if dates and time and time.date().isoformat() in dates:
                        scores[index] *= 1.25
                candidates[kind] = nlargest(
                    96, scores.items(), key=lambda item: (item[1], -item[0])
                )
            indices = {
                i
                for hits in candidates.values()
                for index, _ in hits
                for i in history.nearby(index, 2)
            }
            passages = {
                index: (
                    units[index].text,
                    history.sizes[index],
                    tuple(tuple(history.nearby(index, r)) for r in range(3)),
                    words & content_words(units[index].text),
                    history.sessions[index] if units[index].session_id is not None else index // 8,
                )
                for index in indices
            }
            yield query, Prepared(candidates, passages, controls)
