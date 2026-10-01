# -*- coding: utf-8 -*-

import pandas as pd
import pytest
from pathlib import Path

from analysis.strategy_factory.fixed_maturity_cash_and_carry import (
    build_report,
    contract_expiry,
    evaluate_contract,
)
from analysis.strategy_factory.research_contracts import file_sha256


def test_contract_expiry_is_08_utc():
    assert contract_expiry("BTCUSD_240628") == pd.Timestamp("2024-06-28 08:00:00")


@pytest.mark.parametrize("expiry_price", [50.0, 200.0])
def test_locked_inverse_future_payoff_is_direction_neutral(expiry_price):
    index = pd.date_range("2024-04-29 08:00:00", periods=3, freq="h")
    spot = pd.DataFrame(
        {
            "timestamp": index,
            "open": [100.0, 100.0, expiry_price],
            "close": [100.0, 100.0, expiry_price],
        }
    )
    future = pd.DataFrame(
        {
            "timestamp": index,
            "open": [102.0, 102.0, expiry_price],
            "close": [102.0, 102.0, expiry_price],
        }
    )

    result = evaluate_contract(
        spot,
        future,
        symbol="BTCUSD_240628",
        total_cost_bps=0.0,
    )

    assert result["trade"] is True
    assert result["signal_to_entry_hours"] == 1.0
    assert result["gross_realized_return_pct"] == pytest.approx(2.0)
    assert result["convergence_error_bps"] == pytest.approx(0.0)


def test_basis_below_cost_derived_threshold_is_skipped():
    index = pd.date_range("2024-04-29 08:00:00", periods=3, freq="h")
    spot = pd.DataFrame(
        {
            "timestamp": index,
            "open": 100.0,
            "close": 100.0,
        }
    )
    future = pd.DataFrame(
        {
            "timestamp": index,
            "open": [100.5, 100.5, 100.0],
            "close": [100.5, 100.5, 100.0],
        }
    )

    result = evaluate_contract(
        spot,
        future,
        symbol="BTCUSD_240628",
        total_cost_bps=60.0,
    )

    assert result["trade"] is False
    assert result["decision"] == "SKIP_BASIS_TOO_LOW"
    assert result["net_return_pct"] == 0.0


def test_real_completed_contract_report_and_lineage_pass():
    report = build_report()
    mechanism = Path(
        "analysis/strategy_factory/mechanisms/fixed_maturity_basis_lock_btc.json"
    )
    blueprint = Path(
        "analysis/strategy_factory/blueprints/fixed_maturity_basis_lock_btc.json"
    )

    assert report["decision"] == "CONSISTENT_INDEPENDENT_STRATEGY_RESEARCH_ONLY"
    assert report["failed_gates"] == []
    assert report["stress"]["contracts_traded"] == 8
    assert report["stress"]["positive_trades"] == 8
    assert report["stress"]["calendar_years_return_pct"]["2026"] == 0.0
    assert file_sha256(mechanism) in blueprint.read_text(encoding="utf-8")
