from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory.economic_optimization_lab import (
    CostScenario,
    _attach_funding,
    _metrics,
    _scenario_rows,
    run,
)


def _fixture() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "candidate_id": "X",
                "symbol": "BTC",
                "side": "LONG",
                "entry_time": pd.Timestamp("2026-01-01T00:00:00Z"),
                "exit_time": pd.Timestamp("2026-01-02T00:00:00Z"),
                "entry_price": 100.0,
                "exit_price": 102.0,
                "gross_return_bps": 200.0,
                "net_return_bps": 180.0,
                "funding_pnl_bps": -2.0,
                "funding_covered": True,
            },
            {
                "candidate_id": "X",
                "symbol": "BTC",
                "side": "LONG",
                "entry_time": pd.Timestamp("2026-01-03T00:00:00Z"),
                "exit_time": pd.Timestamp("2026-01-04T00:00:00Z"),
                "entry_price": 100.0,
                "exit_price": 99.0,
                "gross_return_bps": -100.0,
                "net_return_bps": -120.0,
                "funding_pnl_bps": 1.0,
                "funding_covered": True,
            },
        ]
    )


def test_cost_scenario_math_and_stress_monotonicity():
    base = CostScenario("base", 5.0, 5.0, 0.0, True, True)
    stress = CostScenario("stress", 5.0, 10.0, 20.0, True, True)
    rows, ledger = _scenario_rows("X", _fixture(), [base, stress])
    by_name = {row["scenario"]: row for row in rows}
    assert base.round_trip_bps == 20.0
    assert stress.round_trip_bps == 50.0
    assert by_name["base"]["full_net_return_bps"] == 59.0
    assert by_name["stress"]["full_net_return_bps"] == -1.0
    assert ledger.groupby("cost_scenario")["economic_net_return_bps"].sum()["stress"] < ledger.groupby("cost_scenario")["economic_net_return_bps"].sum()["base"]


def test_maker_taker_cost_uses_asymmetric_legs_and_stays_diagnostic():
    scenario = CostScenario(
        "maker_taker",
        0.0,
        0.0,
        0.0,
        True,
        False,
        entry_fee_bps=2.0,
        exit_fee_bps=5.0,
        entry_slippage_bps=0.0,
        exit_slippage_bps=5.0,
        order_profile="MAKER_ENTRY_TAKER_EXIT",
        fill_model_required=True,
    )
    assert scenario.round_trip_bps == 12.0
    assert scenario.decision_eligible is False
    assert scenario.fill_model_required is True


def test_drawdown_includes_starting_equity():
    frame = pd.DataFrame({"return": [-100.0, 50.0]})
    assert _metrics(frame, "return")["max_drawdown_bps"] == 100.0


def test_funding_sign_is_opposite_for_long_and_short(monkeypatch):
    times = np.array(["2026-01-01T08:00:00", "2026-01-01T16:00:00"], dtype="datetime64[ns]")
    cumulative = np.array([0.0, 0.0001, 0.0003])

    def fake_lookup(symbol: str):
        return times, cumulative, {"status": "AVAILABLE", "symbol": symbol}

    monkeypatch.setattr("analysis.strategy_factory.economic_optimization_lab._funding_lookup", fake_lookup)
    frame = pd.DataFrame(
        [
            {"symbol": "BTC", "side": "LONG", "entry_time": "2026-01-01T00:00:00Z", "exit_time": "2026-01-01T20:00:00Z"},
            {"symbol": "BTC", "side": "SHORT", "entry_time": "2026-01-01T00:00:00Z", "exit_time": "2026-01-01T20:00:00Z"},
        ]
    )
    result, _ = _attach_funding(frame)
    assert result.iloc[0]["funding_pnl_bps"] == pytest.approx(-3.0)
    assert result.iloc[1]["funding_pnl_bps"] == pytest.approx(3.0)


def test_real_frozen_surface_foundation_has_five_candidates_and_blocks_risk_selection():
    report, costs, risk, ledger, _ = run()
    assert report["candidate_count"] == 5
    assert report["decision"] == "FOUNDATION_READY_EXIT_RISK_RESEARCH_REQUIRED"
    assert all(item["configured_cost_parity"] == "PASS" for item in report["candidates"])
    assert all(item["risk_sizing_status"] == "BLOCKED_UNTIL_STOP_EXIT_SELECTED" for item in report["candidates"])
    assert report["selection_policy"]["preselected_risk_budget_pct"] is None
    assert report["selection_policy"]["preselected_leverage"] is None
    assert set(costs["candidate_id"]) == {item["candidate_id"] for item in report["candidates"]}
    assert len(risk) > 0
    assert len(ledger) > 0
