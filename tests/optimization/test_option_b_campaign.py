"""Offline unit tests for the Option B publication campaign preflight and dedup harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gluomem_bench.optimization.option_b_campaign import (
    DUAL_CURVE_POINTS,
    EmptyGenerationError,
    SessionDistillCache,
    canonical_session_key,
    parse_nonempty_json_object,
    run_dual_curve_offline_smoke,
    verify_locomo_dataset,
    verify_longmemeval_s_dedup,
)


def test_parse_nonempty_json_object_rejects_whitespace_and_none():
    for blank in (None, "", "   \n\t "):
        with pytest.raises(EmptyGenerationError):
            parse_nonempty_json_object(blank)
    assert parse_nonempty_json_object('```json\n{"observations": []}\n```') == {"observations": []}


def test_session_distill_cache_dedup_is_question_independent_and_retries_blank(tmp_path: Path):
    cache_path = tmp_path / "l1_cache.jsonl"
    cache = SessionDistillCache(cache_path)
    turns = [{"uid": "0", "role": "user", "speaker": "user", "text": "I moved to Lisbon in May."}]

    # Key depends strictly on (prompt, model, session_date, turns)
    k1 = canonical_session_key(
        prompt_sha="p1", model="deepseek-v4.1-flash", session_date="2026-05-01", turns=turns
    )
    k2 = canonical_session_key(
        prompt_sha="p1", model="deepseek-v4.1-flash", session_date="2026-05-01", turns=turns
    )
    k_diff_date = canonical_session_key(
        prompt_sha="p1", model="deepseek-v4.1-flash", session_date="2026-05-02", turns=turns
    )
    assert k1 == k2
    assert k1 != k_diff_date

    attempts = {"n": 0}

    def flaky_distill() -> dict[str, object]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise EmptyGenerationError("blank completion")
        return {"observations": [{"fact": "User moved to Lisbon in May 2026."}]}

    rec1 = cache.get_or_compute(
        prompt_sha="p1",
        model="deepseek-v4.1-flash",
        session_date="2026-05-01",
        turns=turns,
        compute_fn=flaky_distill,
    )
    assert attempts["n"] == 2
    assert cache.misses == 1 and cache.hits == 0

    # Re-loading from disk replays identically with zero extra LLM calls
    reloaded = SessionDistillCache(cache_path)
    rec2 = reloaded.get_or_compute(
        prompt_sha="p1",
        model="deepseek-v4.1-flash",
        session_date="2026-05-01",
        turns=turns,
        compute_fn=lambda: (_ for _ in ()).throw(AssertionError("should hit cache")),
    )
    assert rec2["result"] == rec1["result"]
    assert reloaded.hits == 1 and reloaded.misses == 0


def test_longmemeval_s_and_locomo_verifiers(tmp_path: Path):
    lme = tmp_path / "lme.json"
    shared_session = [{"role": "user", "content": "Shared filler session."}]
    lme.write_text(
        json.dumps(
            [
                {
                    "question_id": "q1",
                    "question_type": "temporal-reasoning",
                    "haystack_dates": ["2026/01/01 (Thu) 10:00", "2026/01/02 (Fri) 10:00"],
                    "haystack_sessions": [
                        shared_session,
                        [{"role": "user", "content": "Unique A"}],
                    ],
                },
                {
                    "question_id": "q2_abs",
                    "question_type": "single-session-user",
                    "haystack_dates": ["2026/01/01 (Thu) 10:00", "2026/01/03 (Sat) 10:00"],
                    "haystack_sessions": [
                        shared_session,
                        [{"role": "user", "content": "Unique B"}],
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    lme_stats = verify_longmemeval_s_dedup(lme)
    assert lme_stats["questions"] == 2
    assert lme_stats["total_session_occurrences"] == 4
    assert lme_stats["unique_sessions"] == 3
    assert lme_stats["categories"] == {"abstention": 1, "temporal-reasoning": 1}

    locomo = tmp_path / "locomo.json"
    locomo.write_text(
        json.dumps(
            [
                {
                    "conversation": {"session_1": [], "session_2": []},
                    "qa": [{"category": 1}, {"category": 4}, {"category": 5}],
                }
            ]
        ),
        encoding="utf-8",
    )
    loc_stats = verify_locomo_dataset(locomo)
    assert loc_stats["conversations"] == 1
    assert loc_stats["sessions"] == 2
    assert loc_stats["eligible_questions_cat1_4"] == 2
    assert loc_stats["total_questions_all_cats"] == 3


def test_dual_curve_offline_smoke_enforces_verbatim_floor_and_budgets(tmp_path: Path):
    units = [
        {
            "session_key": f"s{i}",
            "speaker": "Alex",
            "is_user": True,
            "content": (
                f"[2026-05-{1 + (i % 28):02d}] Alex: Verbatim photon turbine note #{i} "
                + ("context " * 12)
            ),
        }
        for i in range(40)
    ]
    observations = [
        {
            "session_key": f"s{i}",
            "session_date": f"2026-05-{1 + (i % 28):02d}",
            "fact": f"Alex discussed photon turbine calibration step #{i} " + ("summary " * 14),
            "source_idx": i,
            "turn_id": f"D{i}:1",
        }
        for i in range(40)
    ]
    res = run_dual_curve_offline_smoke(
        tmp_path / "smoke.db",
        units=units,
        observations=observations,
        profile_entries={"role": "Alex leads photon turbine engineering."},
        query="photon turbine calibration",
        curves=DUAL_CURVE_POINTS,
    )
    for pt in DUAL_CURVE_POINTS:
        row = res[pt.name]
        assert row["bytes_used"] <= pt.max_bytes
        assert row["unit_count"] >= 1, f"L2 verbatim floor failed for {pt.name}"
