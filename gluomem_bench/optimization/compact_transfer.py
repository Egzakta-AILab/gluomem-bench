"""Evaluate exact sentence composition against equal-budget character retrieval."""

import argparse
import itertools
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from time import perf_counter

from . import campaign, decision_reader, scaled_ada, scaled_gepa
from . import scale_retrieval_study as prior
from . import scaled_rank as rank
from .chrono_reader import sha
from .scale_retrieval import CHAR, content_words
from .turn_policy_trial import frozen

OUT = prior.OUT.parents[1] / "compact-261203/transfer"
BUDGET = 2048
ATTEMPTS = 16
SEEDS = (42, 187)
SPACE = {
    "parent_weight": [25, 60, 90],
    "density": [0, 50],
    "expansion": ["none", "linked", "always"],
    "per_turn": [1, 3],
}
BASE = {"parent_weight": 60, "density": 50, "expansion": "linked", "per_turn": 1}
PREFIX = re.compile(r"^(?:\[\d{4}-\d{2}-\d{2}\] )?(?:[^\n:\s]+(?: [^\n:\s]+){0,3}: )?")
BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
ANAPHORA = re.compile(r"^(?:it|this|that|these|those|they|he|she|its|their|then|there)\b", re.I)


@dataclass(frozen=True, slots=True)
class Slice:
    offset: int
    body: str
    rendered: str
    size: int
    words: frozenset


def spans(text):
    """Collect literal source sentences or word-aligned fragments of oversized sentences."""
    size = PREFIX.match(text).end()
    prefix, body = text[:size], text[size:]
    result = []
    pos = 0
    boundaries = [*((m.start(), m.end()) for m in BOUNDARY.finditer(body)), (len(body), len(body))]
    for end, next_pos in boundaries:
        surface = body[pos:end]
        if not surface.strip():
            pos = next_pos
            continue
        words = list(re.finditer(r"\S+", surface))
        if len(surface.encode()) <= 384:
            ranges = [(words[0].start(), words[-1].end())]
        else:
            ranges = [
                (words[i].start(), words[min(i + 27, len(words) - 1)].end())
                for i in range(0, len(words), 28)
            ]
        for start, stop in ranges:
            piece = surface[start:stop]
            rendered = prefix + piece + "\n"
            if (encoded := len(rendered.encode())) <= BUDGET:
                result.append(
                    Slice(size + pos + start, piece, rendered, encoded, content_words(piece))
                )
        pos = next_pos
    return tuple(result)


def char_packet(history, char, budget):
    """Use the original fixed character-density order with a supplied byte cap."""
    order = sorted(char.hits(), key=lambda hit: (-hit[1] / history.sizes[hit[0]] ** 0.5, hit[0]))
    selected = []
    for index, _ in order:
        size = history.sizes[index]
        if size <= budget:
            selected.append(index)
            budget -= size
        if budget < history.min_size:
            break
    return "".join(history.units[index].text + "\n" for index in sorted(selected))


@dataclass(slots=True)
class Prepared:
    turns: dict
    anchors: list
    words: frozenset
    char: str
    prior_char: str
    local_ms: float
    char_ms: float

    def packet(self, policy, cap=BUDGET):
        weight = policy["parent_weight"] / 100
        exponent = policy["density"] / 100
        ordered = sorted(
            self.anchors,
            key=lambda item: (
                -(weight * item[0] + (1 - weight) * item[1]) / item[2] ** exponent,
                item[3],
                item[4],
            ),
        )
        selected, rendered = {}, set()
        used = 0
        per_source = defaultdict(int)

        def add(turn, index):
            nonlocal used
            piece = self.turns[turn][index]
            if (turn, index) in selected or piece.rendered in rendered or used + piece.size > cap:
                return False
            selected[turn, index] = piece.rendered
            rendered.add(piece.rendered)
            used += piece.size
            return True

        for _, _, _, turn, index in ordered:
            if per_source[turn] >= policy["per_turn"] or not add(turn, index):
                continue
            per_source[turn] += 1
            if policy["expansion"] == "none":
                continue
            anchor = self.turns[turn][index]
            for nearby in (index - 1, index + 1):
                if not 0 <= nearby < len(self.turns[turn]):
                    continue
                adjacent = self.turns[turn][nearby]
                linked = (
                    adjacent.words & self.words
                    or adjacent.words & anchor.words
                    or ANAPHORA.match(anchor.body if nearby < index else adjacent.body)
                )
                if (policy["expansion"] == "always" or linked) and add(turn, nearby):
                    break
        return "".join(selected[cell] for cell in sorted(selected))


def prepare(cases):
    for group in prior.per_history(cases):
        units = rank._dated(group[0].units)
        history = rank._History.build(units)
        memo = {}
        for offset in range(0, len(group), 24):
            batch = group[offset : offset + 24]
            start = perf_counter()
            rankings = rank._rank_group(history, [c.query for c in batch], ("char",))
            rank_ms = (perf_counter() - start) * 1000 / len(batch)
            for c in batch:
                char = rankings[c.query]["char"]
                start = perf_counter()
                control = char_packet(history, char, BUDGET)
                char_ms = rank_ms + (perf_counter() - start) * 1000
                start = perf_counter()
                words = content_words(c.query)
                hits = list(islice(char.hits(), 48))
                turns, anchors = {}, []
                top = max((s for _, s in hits), default=1) or 1
                for turn, parent in hits:
                    if turn not in memo:
                        memo[turn] = spans(units[turn].text)
                    turns[turn] = memo[turn]
                    for index, piece in enumerate(turns[turn]):
                        match = len(words & piece.words) / max(1, len(words))
                        anchors.append((parent / top, match, piece.size, turn, index))
                local_ms = rank_ms + (perf_counter() - start) * 1000
                large_control = rank._pack(history, (char,), CHAR).text
                yield c, Prepared(turns, anchors, words, control, large_control, local_ms, char_ms)


def limited(cases, number):
    pools = defaultdict(list)
    for case in cases:
        pools[case.dataset, case.group].append(case)
    for group in pools.values():
        group.sort(key=lambda c: sha(["compact-composition", c.task, c.id]))
    selected = defaultdict(list)
    for n in range(max(map(len, pools.values()))):
        for (family, _), group in sorted(pools.items(), key=lambda item: sha(item[0])):
            if len(selected[family]) < number and len(group) > n:
                selected[family].append(group[n])
        if all(len(rows) >= number for rows in selected.values()):
            break
    return [c for rows in selected.values() for c in rows]


def score_factory(items):
    cache = {}

    def score(policy):
        key = sha(policy)
        if key not in cache:
            strata = defaultdict(list)
            for family, task, item, reference in items:
                evidence = item.char if policy is None else item.packet(policy)
                strata[family, task].append(prior.evaluate(evidence, reference))
            cache[key] = prior.aggregate(strata)
        return cache[key]

    return score


def items(cases):
    annotated = [(case, prior.witness(case)) for case in cases]
    witness = {prior.key(case): ref for case, ref in annotated if ref is not None}
    return [
        (c.dataset, c.task, item, witness[prior.key(c)])
        for c, item in prepare([case for case, ref in annotated if ref is not None])
    ]


def freeze_design():
    OUT.mkdir(parents=True, exist_ok=True)
    design = {
        "source": decision_reader.digest_file(Path(__file__)),
        "archive_roster": sha(prior.read("roster.json")),
        "base": BASE,
        "space": SPACE,
        "attempts": ATTEMPTS,
        "seeds": list(SEEDS),
        "budget": BUDGET,
        "archive_scope": "same previously read 192 approved requests",
        "selection": "validation annotated proxy chooses among discovery seed-method winners",
        "proxy": (
            "prior answer/support content recall, task then family macro; abstentions excluded"
        ),
    }
    frozen(OUT / "design.json", design)
    return design


def search():
    design = freeze_design()
    panels = prior.load_panels()
    discovery, validation = prior.discovery_split(panels["development"])
    discovery, validation = limited(discovery, 56), limited(validation, 32)
    groups = [
        {(c.dataset, c.group) for c in roster}
        for roster in (discovery, validation, panels["confirmation"])
    ]
    if any(left & right for left, right in itertools.combinations(groups, 2)):
        raise ValueError("History groups must remain disjoint")
    discovery_items = items(discovery)
    score = score_factory(discovery_items)
    print("discovery eligible", len(discovery_items), flush=True)
    winners = {}
    universe = [dict(zip(SPACE, cfg, strict=True)) for cfg in itertools.product(*SPACE.values())]
    for seed, method in itertools.product(SEEDS, ("gepa", "ada", "random")):
        if method != "random":
            engine = scaled_gepa if method == "gepa" else scaled_ada
            result = engine.search(BASE, SPACE, score, attempts=ATTEMPTS, seed=seed)
        else:
            sample = [
                BASE,
                *random.Random(seed).sample([p for p in universe if p != BASE], ATTEMPTS - 1),
            ]
            trials = [{"policy": p, **score(p)} for p in sample]
            winner = max(trials, key=lambda row: row["fitness"])
            result = {
                "winner": winner["policy"],
                "winner_fitness": winner["fitness"],
                "evaluations": trials,
            }
        winners[f"{method}-{seed}"] = result["winner"]
        campaign.write_json(OUT / f"{method}-{seed}.json", result)
    validation_items = items(validation)
    assess = score_factory(validation_items)
    val_scores = {name: assess(policy) for name, policy in winners.items()}
    selected = max(winners, key=lambda name: (val_scores[name]["fitness"], name))
    selection = {
        "design": sha(design),
        "candidate": winners[selected],
        "winner": selected,
        "winners": winners,
        "validation": val_scores,
        "validation_char": assess(None),
        "discovery_char": score(None),
        "counts": [len(discovery_items), len(validation_items)],
        "groups": [len(g) for g in groups],
    }
    frozen(OUT / "freeze.json", selection)
    print("selected", selected, selection["candidate"], val_scores[selected]["fitness"], flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    search()
