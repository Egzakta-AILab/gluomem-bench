"""Offline unit tests for Phase 2 LongMemEval-S runner (zero API calls)."""

from __future__ import annotations

import pytest

from gluomem_bench.bench.upstream_scoring import load_longmemeval_prompt
from gluomem_bench.optimization.option_b_campaign import EmptyGenerationError
from gluomem_bench.optimization.phase2_longmemeval_full import (
    DEFAULT_DATA_PATH,
    DEFAULT_SCORER_PATH,
    chunk_turn_text,
    load_full_longmemeval_s,
    parse_lme_date,
    parse_yes_no_verdict,
)


def test_parse_lme_date_and_yes_no_verdict() -> None:
    assert parse_lme_date("2023/05/30 (Tue) 23:40") == "2023-05-30"
    assert parse_lme_date("2023/04/10 (Mon) 00:05") == "2023-04-10"
    assert parse_yes_no_verdict("Yes.")[0] is True
    assert parse_yes_no_verdict("no")[0] is False
    with pytest.raises(EmptyGenerationError):
        parse_yes_no_verdict("  ")


def test_chunk_turn_text_preserves_short_and_splits_long() -> None:
    short = "I graduated with a Business Administration degree."
    assert chunk_turn_text(short, max_chars=1000) == [short]

    long_text = "\n\n".join(f"Paragraph {i}: " + ("word " * 80) for i in range(6))
    chunks = chunk_turn_text(long_text, max_chars=1000, overlap=100)
    assert len(chunks) >= 3
    assert all(len(c) <= 1000 for c in chunks)
    assert "Paragraph 0:" in chunks[0]
    assert "Paragraph 5:" in chunks[-1]


def test_pinned_scorer_and_dataset_integrity() -> None:
    if not (DEFAULT_DATA_PATH.is_file() and DEFAULT_SCORER_PATH.is_file()):
        pytest.skip("LongMemEval-S data or scorer not staged locally")
    prompt_fn = load_longmemeval_prompt(DEFAULT_SCORER_PATH)
    p = prompt_fn("temporal-reasoning", "When?", "May 7, 2023", "May 7, 2023", abstention=False)
    assert "off-by-one" in p
    items = load_full_longmemeval_s(DEFAULT_DATA_PATH, verify_pin=True)
    assert len(items) == 500
    assert sum(1 for x in items if x["is_abstention"]) == 30
