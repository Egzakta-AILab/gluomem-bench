"""Zero-LLM Stage-1 retrieval primitives for GluoMem & SkyDiscover evolution.

Provides:
  1. Deterministic relative-date anchoring (EN + SR) relative to a turn's session date,
     attaching non-mutating calendar anchors without modifying verbatim quotes.
  2. Lightweight Unicode entity / identifier extraction and cross-session co-occurrence
     1-hop bridge scoring (zero LLM, <2 ms per query).
  3. Zero-LLM query-intent feature extraction (temporal, entity/exact, preference/persona,
     historical/update cues) for adaptive multi-lane fusion.
  4. Token-budgeted submodular set-coverage packer rewarding distinct entities, dates,
     and speakers while penalizing same-event redundancy.
"""

from __future__ import annotations

import calendar
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

_WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "ponedeljak": 0,
    "понедељак": 0,
    "tuesday": 1,
    "tue": 1,
    "utorak": 1,
    "уторак": 1,
    "wednesday": 2,
    "wed": 2,
    "sreda": 2,
    "среда": 2,
    "srede": 2,
    "thursday": 3,
    "thu": 3,
    "cetvrtak": 3,
    "četvrtak": 3,
    "четвртак": 3,
    "friday": 4,
    "fri": 4,
    "petak": 4,
    "петак": 4,
    "saturday": 5,
    "sat": 5,
    "subota": 5,
    "субота": 5,
    "sunday": 6,
    "sun": 6,
    "nedelja": 6,
    "недеља": 6,
}

_NUM_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "couple": 2,
    "jedan": 1,
    "dva": 2,
    "tri": 3,
    "cetiri": 4,
    "četiri": 4,
    "pet": 5,
}

_REL_OFFSET_RE = re.compile(
    r"\b(in\s+)?(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|couple\s+of)\s+"
    r"(day|days|week|weeks|month|months|year|years)\s*(ago|later|from\s+now|before|after)?\b",
    re.IGNORECASE,
)
_LAST_NEXT_UNIT_RE = re.compile(
    r"\b(last|next|this|past|upcoming|prošl\w*|prosl\w*|naredn\w*|sledeć\w*|sledec\w*)\s+"
    r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month|year|"
    r"weekend|nedelj\w*|mesec\w*|godin\w*|petak|ponedeljak|utorak|sred\w*|četvrtak|subot\w*)\b",
    re.IGNORECASE,
)
_EXPLICIT_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}"
    r"(?:(?:st|nd|rd|th)?,?\s*\d{4})?|"
    r"\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+\d{4})?)\b",
    re.IGNORECASE,
)

_TEMPORAL_QUERY_RE = re.compile(
    r"\b(when|date|year|month|day|week|how\s+long|how\s+many\s+(?:days|weeks|months|years)|"
    r"before|after|since|until|ago|first|last|latest|previous|prior|originally|earlier|"
    r"kada|kad|datum|godin\w*|mesec\w*|ranije|prethodn\w*|sada|сада)\b",
    re.IGNORECASE,
)
_PREF_QUERY_RE = re.compile(
    r"\b(prefer\w*|favorite|favourite|like|likes|love|hate|dislike|recommend\w*|suggest\w*|"
    r"style|habit|routine|usually|always|never|diet|allergy|format|tone|preference)\b",
    re.IGNORECASE,
)
_HISTORY_QUERY_RE = re.compile(
    r"\b(previous\w*|former\w*|earlier|used\s+to|originally|before\s+the\s+change|"
    r"before\s+any\s+move|old\s+|prior\s+|prethodn\w*|ranij\w*)\b",
    re.IGNORECASE,
)
_ENTITY_RE = re.compile(
    r"\b(?:[A-ZČĆŽŠĐЉЊЂЋЖШЧЏ][^\W_]{1,}(?:\s+[A-ZČĆŽŠĐЉЊЂЋЖШЧЏ][^\W_]{1,}){0,2}|"
    r"[A-Za-z]{2,}[-_]\d+|\d{3,})\b",
    re.UNICODE,
)
_COMMON_CAPS = frozenset(
    {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "What",
        "When",
        "Where",
        "Which",
        "Who",
        "Why",
        "How",
        "Did",
        "Does",
        "Have",
        "Has",
        "Was",
        "Were",
        "Are",
        "Can",
        "Could",
        "Would",
        "Should",
        "Will",
        "Yes",
        "Yeah",
        "Hey",
        "Hi",
        "Hello",
        "Thanks",
        "Thank",
        "Sure",
        "Well",
        "Just",
        "Also",
        "Really",
        "Actually",
        "Maybe",
        "Today",
        "Tomorrow",
        "Yesterday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "User",
        "Assistant",
        "Speaker",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    }
)


def _add_months(d: date, delta: int) -> date:
    m = d.month - 1 + delta
    y = d.year + m // 12
    m = m % 12 + 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return date(y, m, day)


def extract_resolved_dates(text: str, anchor: date | None) -> tuple[str, ...]:
    """Deterministically resolve relative temporal phrases against ``anchor``."""
    if anchor is None:
        return ()
    low = text.casefold()
    out: list[str] = []

    def add(d: date) -> None:
        iso = d.isoformat()
        if iso not in out:
            out.append(iso)
            out.append(d.strftime("%B %Y"))
            out.append(d.strftime("%B %d, %Y"))

    if "day after tomorrow" in low or "prekosutra" in low:
        add(anchor + timedelta(days=2))
    elif "tomorrow" in low or "sutra" in low or "сутра" in low:
        add(anchor + timedelta(days=1))

    if "day before yesterday" in low or "prekjuce" in low or "prekjuče" in low:
        add(anchor - timedelta(days=2))
    elif "yesterday" in low or "juce" in low or "juče" in low or "јуче" in low:
        add(anchor - timedelta(days=1))

    for m in _REL_OFFSET_RE.finditer(low):
        in_kw, raw_num, unit, direction = m.groups()
        num_key = raw_num.replace(" of", "").strip()
        val = int(num_key) if num_key.isdigit() else _NUM_WORDS.get(num_key, 0)
        if val <= 0 or val > 50:
            continue
        if direction in {"ago", "before"}:
            sign = -1
        elif in_kw or direction in {"later", "from now", "after"}:
            sign = 1
        else:
            continue
        if unit.startswith("day"):
            add(anchor + timedelta(days=sign * val))
        elif unit.startswith("week"):
            add(anchor + timedelta(days=sign * 7 * val))
        elif unit.startswith("month"):
            add(_add_months(anchor, sign * val))
        elif unit.startswith("year"):
            add(_add_months(anchor, sign * 12 * val))

    for m in _LAST_NEXT_UNIT_RE.finditer(low):
        mod, unit = m.group(1), m.group(2)
        is_past = mod.startswith(("last", "past", "prošl", "prosl"))
        is_future = mod.startswith(("next", "upcoming", "naredn", "slede"))
        if not (is_past or is_future):
            continue
        sign = -1 if is_past else 1
        if unit in _WEEKDAYS:
            target_wd = _WEEKDAYS[unit]
            diff = (target_wd - anchor.weekday()) % 7
            if sign < 0:
                delta = -(7 if diff == 0 else (7 - diff))
            else:
                delta = 7 if diff == 0 else diff
            add(anchor + timedelta(days=delta))
        elif unit.startswith(("week", "nedelj")):
            add(anchor + timedelta(days=sign * 7))
        elif unit.startswith(("month", "mesec")):
            add(_add_months(anchor, sign))
        elif unit.startswith(("year", "godin")):
            add(_add_months(anchor, sign * 12))

    # Deduplicate preserving order
    return tuple(dict.fromkeys(out))


def extract_entities(text: str) -> frozenset[str]:
    """Extract lightweight proper-noun / identifier entities without an LLM."""
    ents: set[str] = set()
    for m in _ENTITY_RE.finditer(text):
        tok = m.group(0).strip()
        if tok in _COMMON_CAPS or len(tok) < 2:
            continue
        # Strip leading speaker prefix patterns like "Caroline" only if not useful;
        # speaker names ARE useful entities for multi-hop!
        ents.add(tok.casefold())
    return frozenset(ents)


@dataclass(frozen=True)
class QueryIntent:
    is_temporal: bool
    is_preference: bool
    is_historical: bool
    has_explicit_date: bool
    entities: frozenset[str]


def parse_query_intent(query: str) -> QueryIntent:
    return QueryIntent(
        is_temporal=bool(_TEMPORAL_QUERY_RE.search(query)) or bool(_EXPLICIT_DATE_RE.search(query)),
        is_preference=bool(_PREF_QUERY_RE.search(query)),
        is_historical=bool(_HISTORY_QUERY_RE.search(query)),
        has_explicit_date=bool(_EXPLICIT_DATE_RE.search(query)),
        entities=extract_entities(query),
    )


def entity_bridge_scores(
    base_scores: np.ndarray,
    unit_entities: list[frozenset[str]],
    session_keys: list[str | None],
    query_entities: frozenset[str],
    *,
    top_seeds: int = 5,
    bridge_weight: float = 0.25,
) -> np.ndarray:
    """Zero-LLM 1-hop cross-session entity bridge boost (HippoRAG-2 inspired)."""
    n = len(base_scores)
    if n == 0 or bridge_weight <= 0:
        return np.zeros(n, dtype=np.float64)
    seed_idx = np.argsort(-base_scores, kind="stable")[:top_seeds]
    ent_df: Counter[str] = Counter()
    for ents in unit_entities:
        for e in ents:
            ent_df[e] += 1

    # Collect rare/medium-frequency bridge entities from top seed hits
    bridge_weights: dict[str, float] = defaultdict(float)
    seed_sessions: set[str | None] = set()
    for idx in seed_idx:
        i = int(idx)
        if base_scores[i] <= 0:
            continue
        seed_sessions.add(session_keys[i])
        for e in unit_entities[i]:
            df = ent_df[e]
            if df <= 1 or df > max(12, n * 0.15):
                continue
            idf = 1.0 / np.log2(2.0 + df)
            bonus = 1.5 if e in query_entities else 1.0
            bridge_weights[e] = max(bridge_weights[e], float(base_scores[i]) * idf * bonus)

    if not bridge_weights:
        return np.zeros(n, dtype=np.float64)

    boost = np.zeros(n, dtype=np.float64)
    for i, ents in enumerate(unit_entities):
        if not ents:
            continue
        val = sum(bridge_weights[e] for e in ents if e in bridge_weights)
        if val > 0:
            # Slightly favor cross-session bridges to surface the 2nd hop
            cross = 1.25 if session_keys[i] not in seed_sessions else 0.8
            boost[i] = val * cross
    mx = float(boost.max())
    if mx > 0:
        boost = (boost / mx) * bridge_weight
    return boost


def submodular_pack(
    scores: np.ndarray,
    sizes: np.ndarray,
    unit_entities: list[frozenset[str]],
    session_keys: list[str | None],
    *,
    budget: int,
    same_session_decay: float = 0.72,
    new_entity_bonus: float = 0.18,
    min_score: float = 0.0,
) -> list[int]:
    """Greedy submodular set-coverage packer penalizing same-session redundancy."""
    n = len(scores)
    chosen: list[int] = []
    remaining = budget
    session_counts: Counter[str | None] = Counter()
    covered_entities: set[str] = set()
    available = [i for i in range(n) if scores[i] > min_score and sizes[i] <= budget]
    # Pre-limit to top 160 candidates by base score for sub-ms packing speed
    available.sort(key=lambda i: (-float(scores[i]), i))
    pool = available[:160]

    while pool and remaining > 0:
        best_i = -1
        best_gain = -1.0
        for i in pool:
            sz = int(sizes[i])
            if sz > remaining:
                continue
            sk = session_keys[i]
            decay = same_session_decay ** session_counts[sk]
            novel_ents = len(unit_entities[i] - covered_entities)
            ent_mult = 1.0 + new_entity_bonus * min(novel_ents, 4)
            gain = float(scores[i]) * decay * ent_mult
            if gain > best_gain:
                best_gain = gain
                best_i = i
        if best_i < 0 or best_gain <= 0:
            break
        chosen.append(best_i)
        remaining -= int(sizes[best_i])
        session_counts[session_keys[best_i]] += 1
        covered_entities.update(unit_entities[best_i])
        pool.remove(best_i)
    chosen.sort()
    return chosen
