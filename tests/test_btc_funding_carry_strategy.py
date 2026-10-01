# -*- coding: utf-8 -*-

import pandas as pd
import pytest

from analysis.strategy_factory.btc_funding_carry_strategy import (
    evaluate_period,
    simulate_monthly_rebalanced_carry,
)


def test_positive_funding_is_received_by_delta_neutral_short():
    index = pd.date_range("2026-01-01", periods=4, freq="8h")
    frame = pd.DataFrame(
        {
            "funding_rate": [0.0, 0.001, 0.001, 0.001],
            "spot": [100.0, 101.0, 102.0, 103.0],
            "mark": [100.0, 101.0, 102.0, 103.0],
        },
        index=index,
    )

    result = evaluate_period(frame, cost_bps_hedge_notional=0.0)

    assert result["spot_perp_hedge_price_return_pct"] == pytest.approx(0.0)
    assert result["funding_capital_return_pct"] > 0.0
    assert result["capital_return_pct"] > 0.0


def test_first_funding_settlement_is_not_earned():
    index = pd.date_range("2026-01-01", periods=2, freq="8h")
    frame = pd.DataFrame(
        {
            "funding_rate": [0.10, 0.0],
            "spot": [100.0, 100.0],
            "mark": [100.0, 100.0],
        },
        index=index,
    )

    result = evaluate_period(frame, cost_bps_hedge_notional=0.0)

    assert result["funding_capital_return_pct"] == pytest.approx(0.0)


def test_monthly_rebalance_reports_margin_safety_and_funding_control():
    index = pd.date_range("2026-01-01", periods=180, freq="8h")
    prices = pd.Series(range(100, 280), index=index, dtype=float)
    frame = pd.DataFrame(
        {
            "funding_rate": 0.0001,
            "spot": prices,
            "mark": prices,
        },
        index=index,
    )

    funded = simulate_monthly_rebalanced_carry(
        frame,
        cost_bps_hedge_notional=0.0,
    )
    control = simulate_monthly_rebalanced_carry(
        frame,
        cost_bps_hedge_notional=0.0,
        include_funding=False,
    )

    assert funded["rebalance_count"] >= 1
    assert funded["capital_return_pct"] > control["capital_return_pct"]
    assert funded["minimum_futures_margin_ratio"] > 0.0
