# -*- coding: utf-8 -*-

import pandas as pd

from analysis.strategy_factory.btc_funding_carry_regime_strategy import (
    build_carry_state,
    simulate_conditional_carry,
)


def _frame(rate: float, periods: int = 240) -> pd.DataFrame:
    index = pd.date_range("2025-01-01", periods=periods, freq="8h")
    return pd.DataFrame(
        {
            "funding_rate": rate,
            "spot": 100.0,
            "mark": 100.0,
        },
        index=index,
    )


def test_low_carry_stays_flat():
    result = simulate_conditional_carry(
        _frame(0.0),
        cost_bps_hedge_notional=80.0,
    )

    assert result["entries"] == 0
    assert result["capital_return_pct"] == 0.0


def test_positive_carry_activates_after_causal_warmup():
    frame = _frame(0.0005)
    state = build_carry_state(frame, cost_bps_hedge_notional=80.0)
    first_entry = state.index[state["carry_entry_trigger"]][0]

    assert first_entry >= frame.index[89]
    result = simulate_conditional_carry(
        frame,
        cost_bps_hedge_notional=80.0,
    )
    assert result["entries"] == 1
    assert result["capital_return_pct"] > 0.0


def test_current_settlement_cannot_be_earned_on_entry():
    frame = _frame(0.0, periods=100)
    frame.iloc[:90, frame.columns.get_loc("funding_rate")] = 0.001
    result = simulate_conditional_carry(
        frame,
        cost_bps_hedge_notional=0.0,
    )

    assert result["entries"] == 1
    assert result["active_settlements"] == 10


def test_base_and_stress_costs_do_not_change_signal_identity():
    frame = _frame(0.0001)
    base = build_carry_state(frame, cost_bps_hedge_notional=40.0)
    stress = build_carry_state(frame, cost_bps_hedge_notional=80.0)

    assert base["carry_entry_ok"].equals(stress["carry_entry_ok"])
    assert base["carry_entry_trigger"].equals(stress["carry_entry_trigger"])
    assert base["carry_exit_due"].equals(stress["carry_exit_due"])
