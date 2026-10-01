# -*- coding: utf-8 -*-

import pandas as pd
import pytest

from analysis.strategy_factory.funding_carry_portfolio_strategy import (
    evaluate_portfolio_period,
)


def test_equal_capital_portfolio_averages_sleeve_equity():
    index = pd.date_range("2025-01-01", periods=240, freq="8h")
    frames = {}
    for symbol, rate in (("BTC", 0.0005), ("ETH", 0.0004), ("SOL", 0.0003)):
        frames[symbol] = pd.DataFrame(
            {
                "funding_rate": rate,
                "spot": 100.0,
                "mark": 100.0,
            },
            index=index,
        )

    result = evaluate_portfolio_period(frames, cost_bps=0.0)
    curve = result.pop("_equity_curve")
    sleeve_final = [
        1.0 + row["capital_return_pct"] / 100.0
        for row in result["sleeves"].values()
    ]

    assert curve.iloc[-1] == pytest.approx(sum(sleeve_final) / 3.0)
    assert result["entries"] == 3
