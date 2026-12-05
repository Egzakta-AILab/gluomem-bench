"""Unit tests for the dual tamper-evident meta-optimization budget ledgers."""

from __future__ import annotations

import pytest

from gluomem_bench.optimization.meta_ledger import (
    BudgetExceededError,
    ModelRates,
    ProviderLedger,
    usd_to_micros,
)


def test_ledger_reserve_settle_and_hard_cap(tmp_path):
    ledger = ProviderLedger(tmp_path / "openrouter.sqlite", "openrouter", cap_usd=1.00)
    row1 = ledger.reserve(
        run_id="r1",
        stage="s1",
        model="deepseek/deepseek-v4.1-flash-1017",
        payload_hash="h1",
        est_micros=usd_to_micros(0.60),
    )
    # Pending hold of $0.60 blocks a second $0.50 hold
    with pytest.raises(BudgetExceededError):
        ledger.reserve(
            run_id="r1",
            stage="s1",
            model="deepseek/deepseek-v4.1-flash-1017",
            payload_hash="h2",
            est_micros=usd_to_micros(0.50),
        )
    # Settle first call at $0.10 -> frees $0.50
    ledger.settle(
        row1,
        actual_micros=usd_to_micros(0.10),
        prompt_tokens=1000,
        completion_tokens=200,
        elapsed_ms=150,
    )
    row2 = ledger.reserve(
        run_id="r2",
        stage="s2",
        model="z-ai/glm-5.3-flash",
        payload_hash="h2",
        est_micros=usd_to_micros(0.50),
        run_cap_micros=usd_to_micros(0.55),
    )
    assert row2 > row1
    summary = ledger.summary()
    assert summary["spent_usd"] == pytest.approx(0.10)
    assert summary["pending_usd"] == pytest.approx(0.50)
    assert summary["remaining_usd"] == pytest.approx(0.40)


def test_model_rates_cached_tokens():
    rates = ModelRates(input_per_m=1.0, output_per_m=5.0, cached_input_per_m=0.25)
    # 500k uncached ($0.50) + 500k cached ($0.125) + 100k out ($0.50) = $1.125
    assert rates.compute_micros(1_000_000, 100_000, cached_tokens=500_000) == 1_125_000
