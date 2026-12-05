from datetime import date

import numpy as np

from gluomem_bench.optimization.stage1_retrieval_primitives import (
    entity_bridge_scores,
    extract_entities,
    extract_resolved_dates,
    parse_query_intent,
    submodular_pack,
)


def test_extract_resolved_dates_english_and_serbian():
    anchor = date(2023, 7, 9)  # Sunday
    resolved = extract_resolved_dates(
        "We fly to Vancouver the day after tomorrow and return next Friday.", anchor
    )
    assert "2023-07-11" in resolved
    assert "2023-07-14" in resolved

    sr = extract_resolved_dates("Izveštaj je završen juče a sastanak je sutra.", anchor)
    assert "2023-07-08" in sr
    assert "2023-07-10" in sr


def test_parse_query_intent_detects_temporal_preference_and_history():
    q_t = parse_query_intent("When did Caroline visit Vancouver?")
    assert q_t.is_temporal and not q_t.is_preference
    assert "caroline" in q_t.entities and "vancouver" in q_t.entities

    q_p = parse_query_intent("Which coffee style does the user prefer?")
    assert q_p.is_preference

    q_h = parse_query_intent("What was the previous Saturday shuttle stop before the change?")
    assert q_h.is_historical and q_h.is_temporal


def test_entity_bridge_and_submodular_pack_cover_distinct_sessions():
    units_ents = [
        extract_entities("Alice adopted Daisy in Seattle."),
        extract_entities("Alice walked Daisy at the park."),
        extract_entities("Alice bought Daisy a red collar."),
        extract_entities("Bob took Daisy to Dr. Patel in Portland."),
    ]
    sessions = ["s1", "s1", "s1", "s2"]
    base = np.array([1.0, 0.95, 0.90, 0.70])
    bridge = entity_bridge_scores(base, units_ents, sessions, frozenset({"alice"}))
    assert bridge[3] > 0.0  # cross-session bridge via Daisy

    sizes = np.array([100, 100, 100, 100])
    chosen = submodular_pack(
        base + bridge,
        sizes,
        units_ents,
        sessions,
        budget=200,
        same_session_decay=0.6,
        new_entity_bonus=0.2,
    )
    # Must pick top s1 hit AND cross-session s2 hit instead of two redundant s1 turns
    assert 0 in chosen and 3 in chosen
