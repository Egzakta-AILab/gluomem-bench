from datetime import datetime

import pytest

from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample
from gluomem_bench.optimization.multitask_search import retrieve
from gluomem_bench.optimization.scaled_rank import BASE, BYTE_BUDGET, SPACE, RankCache, packet


def _case(query, units):
    return MemorySample("source", "task", query, "group", "train", query, units)


def test_baseline_matches_existing_timestamped_utf8_pack():
    timestamp = datetime(2023, 3, 7)
    units = (
        ContextUnit("huge", "café " * 1700, session_id="first"),
        ContextUnit("unmatched", "unrelated", session_id="first"),
        ContextUnit("one", "A café", timestamp, "first"),
        ContextUnit("two", "A cafe and a café", timestamp, "second"),
    )
    case = _case("Which café around 2023?", units)
    dated = (
        units[0],
        units[1],
        *(
            ContextUnit(unit.id, f"[2023-03-07] {unit.text}", timestamp, unit.session_id)
            for unit in units[2:]
        ),
    )
    expected = retrieve(case.query, dated, budget_bytes=BYTE_BUDGET)
    assert RankCache([case]).packet(case, BASE) == expected
    assert packet(case, BASE) == expected
    assert expected.ids == ("one", "two")


@pytest.mark.parametrize("ranker", SPACE["ranker"])
def test_cached_and_live_policies_match_for_full_eligible_history(ranker):
    units = (
        ContextUnit("a", "cheese sandwich", session_id="first"),
        ContextUnit("b", "large " * BYTE_BUDGET, session_id="first"),
        ContextUnit("c", "mustard", session_id="second"),
        ContextUnit("d", "jalapeño toast", session_id="second"),
    )
    case = _case("Who had a cheese sandwich?", units)
    unrelated = _case("Who ordered mustard?", units)
    policy = {**BASE, "ranker": ranker, "fusion": "weighted"}
    cached = RankCache([case, unrelated]).packet(case, policy)
    assert cached == packet(case, policy)
    assert "a" in cached.ids
    assert "b" not in cached.ids
    assert cached.bytes_used == len(cached.text.encode("utf-8")) <= BYTE_BUDGET
    assert tuple(unit.id for unit in units if unit.id in cached.ids) == cached.ids


def test_char_and_phrase_channels_use_different_match_features():
    units = (ContextUnit("a", "screenshot"), ContextUnit("b", "screen shot"))
    case = _case("screen shot", units)
    cache = RankCache([case])
    assert cache.packet(case, {**BASE, "ranker": "word"}).ids == ("b",)
    assert cache.packet(case, {**BASE, "ranker": "phrase"}).ids == ("b",)
    assert cache.packet(case, {**BASE, "ranker": "char"}).ids == ("a", "b")


def test_neighbor_expansion_respects_session_boundary():
    units = (
        ContextUnit("outside", "first", session_id="first"),
        ContextUnit("hit", "sandwich", session_id="second"),
        ContextUnit("inside", "also second", session_id="second"),
    )
    case = _case("sandwich", units)
    policy = {**BASE, "neighbors": 2}
    assert packet(case, policy).ids == ("hit", "inside")


def test_depth_limits_the_ranked_candidates_before_packing():
    units = tuple(ContextUnit(str(i), "same") for i in range(100))
    case = _case("same", units)
    cache = RankCache([case])
    shallow = {**BASE, "depth": 24}
    assert len(cache.packet(case, shallow).units) == 24
    assert cache.candidate_ids(case, shallow, 20) == tuple(map(str, range(20)))
    assert cache.candidate_ids(case, shallow) == tuple(map(str, range(24)))
    assert len(cache.packet(case, BASE).units) == 100


def test_rankers_index_the_tail_of_long_histories():
    units = (
        *(ContextUnit(str(i), "routine status") for i in range(1800)),
        ContextUnit("tail", "zebra casserole"),
    )
    case = _case("zebra casserole", units)
    cache = RankCache([case])
    for ranker in SPACE["ranker"]:
        assert "tail" in cache.packet(case, {**BASE, "ranker": ranker, "depth": 24}).ids


def test_unknown_policy_value_is_rejected():
    case = _case("empty", ())
    cache = RankCache([case])
    with pytest.raises(ValueError, match="search space"):
        cache.packet(case, {**BASE, "depth": True})
    assert cache.packet(case, BASE).ids == ()
