"""Single-reader routing over two frozen 4 KiB evidence retrievers."""
import re

from . import scaled_rank as rank
from .conversation_transfer import STOP, TEMPORAL, TurnIndex
from .multitask_search import _terms
from .unified_public import dated

CHAR = "char_seed"
TURN = "anchor-4096-short"
WORD = "word_seed"
CHAR_POLICY = rank.BASE | {"ranker": "char", "pack": "density"}

SCOPE = frozenset("only except override instead current originally original exactly same keep remaining".split())
BROAD = frozenset("both several summarize summary across list each all together compare differences".split())
UNCERTAIN = frozenset("known know missing unknown anything ever whether remember".split())
RULES = {
    "never": ("never", 1), "temporal": ("temporal", 1), "scope": ("scope", 1),
    "broad": ("broad", 1), "uncertain": ("uncertain", 1), "numeric": ("numeric", 1),
    "long_query": ("terms", 12), "very_long_query": ("terms", 18),
    "turn_coverage_25": ("turn_coverage", 25), "turn_coverage_50": ("turn_coverage", 50),
    "turn_concentrated": ("turn_peak", 70), "turn_thin": ("turn_bytes", 512),
    "char_coverage_25": ("char_coverage", 25), "char_coverage_50": ("char_coverage", 50),
    "char_concentrated": ("char_peak", 70), "char_thin": ("char_bytes", 512),
    "turn_advantage": ("coverage_diff", 15), "char_advantage": ("reverse_coverage_diff", 15),
    "disagree_65": ("disagreement", 65), "disagree_85": ("disagreement", 85),
}
SPACE = {"signal": tuple(RULES), "direction": ("high", "low"),
         "guard": ("none", "temporal", "single", "unscoped", "query_short", "has_number")}
BASE = {"signal": "never", "direction": "high", "guard": "none"}


def query_signals(query):
    words = set(_terms(query))
    terms = words - STOP or words
    return terms, {
        "never": 0,
        "temporal": int(bool(words & TEMPORAL)),
        "scope": int(bool(words & SCOPE)),
        "broad": int(bool(words & BROAD)),
        "uncertain": int(bool(words & UNCERTAIN)),
        "numeric": int(any(any(char.isdigit() for char in word) for word in words)),
        "terms": len(terms),
    }


def guard_allows(guard, signals):
    return {
        "none": True, "temporal": bool(signals["temporal"]), "single": not signals["broad"],
        "unscoped": not signals["scope"], "query_short": signals["terms"] < 12,
        "has_number": bool(signals["numeric"]),
    }[guard]


def packet_signals(terms, packets):
    cover, result = {}, {}
    for arm, text in packets.items():
        name = "turn" if arm == TURN else "char"
        hits = [terms.intersection(_terms(line)) for line in text.splitlines()]
        cover[name] = set().union(*hits)
        result[f"{name}_coverage"] = round(100 * len(cover[name]) / max(1, len(terms)))
        result[f"{name}_peak"] = round(100 * max(map(len, hits), default=0) / max(1, len(cover[name])))
        result[f"{name}_bytes"] = len(text.encode())
    if len(cover) == 2:
        difference = result["turn_coverage"] - result["char_coverage"]
        result |= {
            "coverage_diff": difference, "reverse_coverage_diff": -difference,
            "disagreement": round(100 * len(cover["turn"] ^ cover["char"]) /
                                  max(1, len(cover["turn"] | cover["char"]))),
        }
    return result


def choose(policy, signals):
    signal, threshold = RULES[policy["signal"]]
    if not guard_allows(policy["guard"], signals):
        return CHAR
    return TURN if (signals[signal] >= threshold) == (policy["direction"] == "high") else CHAR


def route_packet(policy, query, scoped_units, *, turn_index=None):
    """Use the caller's permitted view. Return one packet, with no model calls."""
    terms, signals = query_signals(query)
    packets = {}

    def make(arm):
        if arm not in packets:
            if arm == TURN:
                index = turn_index if turn_index is not None else TurnIndex(
                    "\n".join(dated(unit) for unit in scoped_units)
                )
                packets[arm] = index.packet(query, expand=False, max_bytes=4096)
            else:
                history = rank._History.build(rank._dated(scoped_units))
                ranking = rank._rank_group(history, (query,), ("char",))[query]["char"]
                packets[arm] = rank._pack(history, (ranking,), CHAR_POLICY).text
        return packets[arm]

    signal, _ = RULES[policy["signal"]]
    if signal not in signals and guard_allows(policy["guard"], signals):
        needed = (TURN,) if signal.startswith("turn_") else (CHAR,) if signal.startswith("char_") else (TURN, CHAR)
        signals.update(packet_signals(terms, {arm: make(arm) for arm in needed}))
    arm = choose(policy, signals)
    return arm, make(arm), len(packets)
