import pandas as pd
import pytest

from analysis.strategy_factory.live_risk_candidate_2026 import (
    BINANCE_MIN_NOTIONAL_USDT,
    LIVE_EQUITY_SAFETY_MULTIPLIER,
    RISK_PER_TRADE,
    classify,
    risk_size_trade,
)


def test_risk_size_trade_uses_stop_budget_instead_of_full_wallet_leverage():
    result = risk_size_trade(
        entry_price=100.0,
        exit_price=110.0,
        stop_price=90.0,
        leverage_cap=5.0,
        risk_per_trade=0.005,
    )

    assert result["stop_pct"] == pytest.approx(0.10)
    assert result["notional_multiple"] == pytest.approx(0.005 / 0.104)
    assert result["risk_sized_return_pct"] == pytest.approx((0.005 / 0.104) * 10.0)


def test_risk_size_trade_includes_cost_buffer_even_for_tight_stop():
    result = risk_size_trade(
        entry_price=100.0,
        exit_price=101.0,
        stop_price=99.99,
        leverage_cap=4.0,
        risk_per_trade=0.005,
        wallet_utilization=0.85,
    )

    assert result["notional_multiple"] == pytest.approx(0.005 / 0.0041)
    assert result["notional_multiple"] < 3.4


def test_live_risk_classification_requires_positive_quarters_and_controlled_dd():
    summary = {
        "trades": 33,
        "compounded_return_pct": 6.0,
        "profit_factor": 2.0,
        "max_drawdown_pct": 2.0,
        "calendar": {
            "q1": {"compounded_return_pct": 3.0},
            "q2": {"compounded_return_pct": 2.0},
        },
    }

    decision, failed = classify(summary)

    assert decision == "LIVE_RISK_PAPER_READY_RESEARCH_ONLY"
    assert failed == []

    summary["calendar"]["q2"]["compounded_return_pct"] = -0.1
    decision, failed = classify(summary)
    assert decision == "LIVE_RISK_RESEARCH_MORE"
    assert "q2_not_positive" in failed


def test_minimum_equity_formula_covers_binance_min_notional_with_safety_margin():
    risk_distance_pct = 0.105
    raw_minimum = BINANCE_MIN_NOTIONAL_USDT * risk_distance_pct / RISK_PER_TRADE
    recommended = raw_minimum * LIVE_EQUITY_SAFETY_MULTIPLIER

    assert raw_minimum == pytest.approx(105.0)
    assert recommended == pytest.approx(126.0)
