"""Offline unit tests for Phase 1 Full Official LoCoMo runner (zero API calls)."""

from __future__ import annotations

import pytest

from gluomem_bench.optimization.option_b_campaign import EmptyGenerationError
from gluomem_bench.optimization.phase1_locomo_full import (
    DEFAULT_DATA_PATH,
    _pack_mem0_items,
    load_full_locomo,
    paired_bootstrap_ci,
    parse_judge_json,
)


def test_parse_judge_json_strict_and_mem0_official() -> None:
    assert parse_judge_json('{"verdict": "yes", "reason": "exact match"}', mode="strict") == (
        True,
        "exact match",
    )
    assert parse_judge_json('{"verdict": "no", "reason": "wrong date"}', mode="strict") == (
        False,
        "wrong date",
    )
    assert parse_judge_json(
        '{"reasoning": "same entity", "label": "CORRECT"}', mode="mem0_official"
    ) == (True, "same entity")
    assert parse_judge_json(
        '{"reasoning": "wrong topic", "label": "WRONG"}', mode="mem0_official"
    ) == (False, "wrong topic")
    with pytest.raises(EmptyGenerationError):
        parse_judge_json("   ", mode="strict")


def test_pack_mem0_items_respects_budget_and_sorts_chronologically() -> None:
    items = [
        {"memory": "Most relevant late memory", "created_at": "2023-09-10T12:00:00Z"},
        {"memory": "Second relevant early memory", "created_at": "2023-05-01T12:00:00Z"},
        {"memory": "Third low priority " + "x" * 500, "created_at": "2023-01-01T12:00:00Z"},
    ]
    pkt = _pack_mem0_items(items, max_bytes=120)
    assert len(pkt.encode("utf-8")) <= 120
    lines = [ln for ln in pkt.splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0].startswith("- [2023-05-01]")
    assert lines[1].startswith("- [2023-09-10]")


def test_paired_bootstrap_ci_deterministic() -> None:
    a = [1.0] * 90 + [0.0] * 10
    b = [1.0] * 80 + [0.0] * 20
    res = paired_bootstrap_ci(a, b, n_resamples=2000, seed=42)
    assert res["n"] == 100
    assert res["diff_pp"] == 10.0
    assert res["a_wins"] == 10
    assert res["b_wins"] == 0
    assert res["significant_gt_zero"] is True


def test_load_full_locomo_verifies_exact_1540_counts() -> None:
    if not DEFAULT_DATA_PATH.is_file():
        pytest.skip("locomo10.json not staged locally")
    convs, qs = load_full_locomo(DEFAULT_DATA_PATH, verify_pin=True)
    assert len(convs) == 10
    assert len(qs) == 1540
    assert len({q["id"] for q in qs}) == 1540
    assert sum(len(c["sessions"]) for c in convs) == 272
