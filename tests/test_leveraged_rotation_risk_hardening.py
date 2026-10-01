# -*- coding: utf-8 -*-

import pandas as pd

from analysis.strategy_factory.leveraged_rotation_risk_hardening import (
    RiskOverlay,
    apply_overlay,
    build_report,
    summarize_overlay,
)


def _synthetic_ledger() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00"),
                "exit_time": pd.Timestamp("2026-01-01 04:00"),
                "symbol": "SOL",
                "component": "a",
                "net_return_bps": -200.0,
                "mae_bps": 250.0,
                "mfe_bps": 20.0,
            },
            {
                "entry_time": pd.Timestamp("2026-01-02 00:00"),
                "exit_time": pd.Timestamp("2026-01-02 04:00"),
                "symbol": "ETH",
                "component": "b",
                "net_return_bps": 1000.0,
                "mae_bps": 10.0,
                "mfe_bps": 1100.0,
            },
            {
                "entry_time": pd.Timestamp("2026-01-03 00:00"),
                "exit_time": pd.Timestamp("2026-01-03 04:00"),
                "symbol": "SOL",
                "component": "a",
                "net_return_bps": 100.0,
                "mae_bps": 50.0,
                "mfe_bps": 200.0,
            },
        ]
    )


def test_apply_overlay_keeps_signal_schedule_and_deleverages_after_realized_loss():
    overlay = RiskOverlay(
        name="test",
        leverage={"SOL": 3, "ETH": 5},
        cooldown_scope="global",
        trigger_loss_pct=-3.0,
        cooldown_trades=2,
        cooldown_scale=0.25,
    )
    result = apply_overlay(_synthetic_ledger(), overlay, stress_bps=20.0)

    assert result["entry_time"].tolist() == _synthetic_ledger()["entry_time"].tolist()
    assert result["exit_time"].tolist() == _synthetic_ledger()["exit_time"].tolist()
    assert result.loc[0, "risk_scale"] == 1.0
    assert result.loc[1, "risk_scale"] == 0.25
    assert result.loc[2, "risk_scale"] == 0.25
    assert result.loc[1, "effective_leverage"] == 1.25


def test_summarize_overlay_reports_drawdown_and_deleveraged_count():
    overlay = RiskOverlay(
        name="test",
        leverage={"SOL": 3, "ETH": 5},
        cooldown_scope="global",
        trigger_loss_pct=-3.0,
        cooldown_trades=1,
        cooldown_scale=0.5,
    )
    result = apply_overlay(_synthetic_ledger(), overlay, stress_bps=20.0)
    summary = summarize_overlay(result)

    assert summary["trades"] == 3
    assert summary["deleveraged_trades"] == 1
    assert summary["max_drawdown_pct"] >= 0.0
    assert summary["monte_carlo_order_risk"]["runs"] > 0


def test_real_2026_risk_hardening_finds_research_only_candidate():
    report, ledger = build_report()

    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["decision"] == "RISK_HARDENING_CANDIDATE_FOUND"
    assert report["recommended_research_overlay"] is not None
    assert not ledger.empty

    baseline = report["baseline"]
    recommended = next(
        row for row in report["variants"] if row["name"] == report["recommended_research_overlay"]
    )
    assert recommended["summary"]["compounded_return_pct"] > baseline["compounded_return_pct"]
    assert recommended["summary"]["max_drawdown_pct"] < baseline["max_drawdown_pct"]
    assert (
        recommended["summary"]["monte_carlo_order_risk"]["max_drawdown_pct"]["p95"]
        < baseline["monte_carlo_order_risk"]["max_drawdown_pct"]["p95"]
    )
