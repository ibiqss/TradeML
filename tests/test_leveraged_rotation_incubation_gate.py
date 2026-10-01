# -*- coding: utf-8 -*-

import pandas as pd

from analysis.strategy_factory.leveraged_rotation_incubation_gate import (
    add_liquidation_proxy_columns,
    build_report,
    evaluate_incubation_readiness,
    liquidation_buffer_summary,
    liquidation_distance_bps,
)


def test_liquidation_distance_shrinks_as_effective_leverage_increases():
    low = liquidation_distance_bps(2.0)
    high = liquidation_distance_bps(5.0)

    assert low > high
    assert high > 0.0


def test_liquidation_proxy_flags_breach_when_mae_exceeds_proxy_distance():
    frame = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01"),
                "exit_time": pd.Timestamp("2026-01-02"),
                "symbol": "SOL",
                "component": "x",
                "effective_leverage": 5.0,
                "mae_bps": 3000.0,
                "portfolio_return_pct": -5.0,
                "deleveraged": False,
            }
        ]
    )
    scored = add_liquidation_proxy_columns(frame)

    assert bool(scored.iloc[0]["liquidation_proxy_breach"])
    assert scored.iloc[0]["liquidation_buffer_pct_proxy"] < 0.0


def test_incubation_readiness_blocks_when_liquidation_proxy_fails():
    risk_report = {
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "recommended_research_overlay": "x",
        "variants": [
            {
                "name": "x",
                "summary": {
                    "compounded_return_pct": 100.0,
                    "max_drawdown_pct": 20.0,
                    "worst_trade_pct": -10.0,
                    "monte_carlo_order_risk": {"max_drawdown_pct": {"p95": 30.0}},
                    "calendar": {
                        "q1": {"compounded_return_pct": 10.0},
                        "q2": {"compounded_return_pct": 10.0},
                    },
                },
            }
        ],
    }
    liquidation = {
        "proxy_breaches": 1,
        "min_buffer_pct": -1.0,
        "p05_buffer_pct": 10.0,
    }

    result = evaluate_incubation_readiness(risk_report, liquidation)

    assert result["state"] == "SHADOW_INCUBATION_BLOCKED"
    assert result["live_state"] == "LIVE_BLOCKED"
    assert "no_proxy_liquidation_breach" in result["failed_gates"]


def test_real_risk_hardened_rotation_is_shadow_ready_but_live_blocked():
    report = build_report()

    assert report["schema_version"] == "leveraged_rotation_incubation_gate_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["decision"] == "SHADOW_INCUBATION_READY_PROXY_PASS"
    assert report["incubation"]["live_state"] == "LIVE_BLOCKED"
    assert report["risk_model"]["exact_exchange_liquidation_model"] is False
    assert report["liquidation_buffer"]["proxy_breaches"] == 0
    assert report["liquidation_buffer"]["min_buffer_pct"] >= 50.0


def test_liquidation_buffer_summary_reports_symbol_breakdown():
    report = build_report()
    summary = report["liquidation_buffer"]

    assert set(summary["per_symbol"]) == {"ETH", "SOL"}
    assert summary["per_symbol"]["ETH"]["max_effective_leverage"] <= 5.0
    assert summary["per_symbol"]["SOL"]["max_effective_leverage"] <= 4.0
