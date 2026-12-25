"""Offline unit tests for Phase 3 BEAM 128K/1M/10M runner (zero API calls)."""

from __future__ import annotations

import pytest

from gluomem_bench.bench.beam_scoring import NativeBeam
from gluomem_bench.optimization.phase3_beam_full import (
    DEFAULT_BEAM_DATA_DIR,
    DEFAULT_NATIVE_SRC_DIR,
    load_beam_split,
    parse_beam_anchor,
)


def test_parse_beam_anchor() -> None:
    assert parse_beam_anchor("March-15-2024") == "2024-03-15"
    assert parse_beam_anchor("July-01-2024") == "2024-07-01"
    assert parse_beam_anchor("2024-07-01") == "2024-07-01"
    assert parse_beam_anchor(None) == ""


def test_load_beam_128k_and_native_scorer_verified() -> None:
    if not (DEFAULT_BEAM_DATA_DIR.is_dir() and DEFAULT_NATIVE_SRC_DIR.is_dir()):
        pytest.skip("BEAM parquet files or native scorer source not staged locally")
    h128, q128 = load_beam_split("beam_128k", beam_data_dir=DEFAULT_BEAM_DATA_DIR, verify_pin=True)
    assert len(h128) == 20
    assert len(q128) == 400
    assert all(len(h["sessions"]) >= 1 for h in h128)
    assert all(q["rubric"] for q in q128)

    nb = NativeBeam.from_directory(DEFAULT_NATIVE_SRC_DIR)
    # Offline smoke on native event_ordering + rubric scoring via synthetic deterministic invoke
    res = nb.evaluate(
        category="event_ordering",
        rubric=["Event A", "Event B"],
        llm_response="Event A\nEvent B",
        probing_question="Order these events.",
        invoke=lambda kind, msgs: (
            "YES"
            if kind == "equivalence"
            and msgs[1]["content"].split("Second snippet:")[0].strip().endswith(
                msgs[1]["content"].split("Second snippet:")[1].strip()
            )
            else (
                "NO"
                if kind == "equivalence"
                else '{"score": 1, "reason": "exact match"}'
            )
        ),
    )
    assert res["tau_norm"] == 1.0
    assert res["llm_judge_score"] == 1.0


def test_load_beam_10m_plan_structure() -> None:
    p10 = DEFAULT_BEAM_DATA_DIR / "10M-00000-of-00002.parquet"
    if not p10.is_file():
        pytest.skip("BEAM-10M parquet not staged locally")
    h10, q10 = load_beam_split("beam_10m", beam_data_dir=DEFAULT_BEAM_DATA_DIR, verify_pin=True)
    assert len(h10) == 10
    assert len(q10) == 200
    tot_turns = sum(len(s["turns"]) for h in h10 for s in h["sessions"])
    assert tot_turns > 150_000


def test_equivalence_markdown_bold_yes_no_normalization() -> None:
    from types import SimpleNamespace

    from gluomem_bench.optimization.phase3_beam_full import _score_beam_native_one

    if not DEFAULT_NATIVE_SRC_DIR.is_dir():
        pytest.skip("BEAM native scorer source not staged locally")
    nb = NativeBeam.from_directory(DEFAULT_NATIVE_SRC_DIR)

    class _FakeJudge:
        model = "openai/gpt-4o-2024-08-06"

        def complete(self, messages, **kwargs):
            if kwargs.get("json_mode"):
                return SimpleNamespace(text='{"score": 1, "reason": "ok"}', cost_usd=0.0)
            user_txt = messages[-1]["content"]
            first = user_txt.split("First snippet:")[1].split("Second snippet:")[0].strip()
            second = user_txt.split("Second snippet:")[1].strip()
            return SimpleNamespace(
                text="**YES**" if first == second else "**NO**",
                cost_usd=0.0,
            )

    sc, detail, _ = _score_beam_native_one(
        native=nb,
        judge_client=_FakeJudge(),  # type: ignore[arg-type]
        q={
            "category": "event_ordering",
            "rubric": ["Event A", "Event B"],
            "question": "Order events.",
        },
        prediction="Event A\nEvent B",
        stage="test_eo",
    )
    assert sc == 1.0
    assert detail["tau_norm"] == 1.0
    assert detail["llm_judge_score"] == 1.0
