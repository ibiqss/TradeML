# -*- coding: utf-8 -*-

from analysis.strategy_factory.short_strategy_inventory import classify_sleeve


def _summary(trades: int, pnl: float, pf: float):
    return {
        "trades": trades,
        "total_pnl_pct_full_notional": pnl,
        "profit_factor": pf,
    }


def test_profitable_stable_sleeve_is_execution_core():
    status, failed = classify_sleeve(
        _summary(30, 20.0, 1.5),
        _summary(20, 8.0, 1.2),
    )

    assert status == "CORE_EXECUTION_PASS_CONTROLS_PENDING"
    assert failed == []


def test_positive_but_weak_sleeve_is_watch():
    status, failed = classify_sleeve(
        _summary(30, 2.0, 1.05),
        _summary(20, -1.0, 0.9),
    )

    assert status == "WATCH"
    assert "recent_180d_pf_lt_1_20" in failed


def test_negative_recent_sleeve_is_killed():
    status, failed = classify_sleeve(
        _summary(30, -5.0, 0.8),
        _summary(20, -2.0, 0.8),
    )

    assert status == "KILL"
    assert "recent_180d_not_positive" in failed
