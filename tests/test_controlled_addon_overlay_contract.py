"""Fast contract checks for the controlled 69k add-on research runner."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.strategy_factory.long_50k_controlled_addon_overlay import (
    BASE_RISK_RESERVE_BPS,
    WALLET_RISK_BPS,
    _context_at_trigger,
    _family_passes,
    _risk_fraction,
)


def _frame() -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC")
    close = np.asarray([100.0, 99.8, 100.1, 100.2, 100.5, 100.8, 101.2, 101.5, 101.8, 102.0, 102.2, 102.5])
    return pd.DataFrame(
        {
            "open": close - 0.05,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "flow_delta": np.linspace(-0.1, 0.2, len(close)),
            "flow_z48": np.zeros(len(close)),
            "delta_ratio_1h": np.full(len(close), 0.1),
            "oi_pct_6": np.full(len(close), 0.01),
            "oi_pct_24": np.full(len(close), 0.02),
        },
        index=index,
    )


def test_risk_fraction_is_bounded_and_distinguishes_requested_actual() -> None:
    full = _risk_fraction(0.25, fees_bps=8.0, slippage_bps=2.0)
    capped = _risk_fraction(0.50, fees_bps=8.0, slippage_bps=2.0)
    assert full["actual_fraction"] == 0.25
    assert capped["actual_fraction"] < 0.50
    assert capped["risk_cap_status"] == "RISK_CAPPED"
    assert capped["risk_after_bps"] <= WALLET_RISK_BPS
    assert capped["risk_before_bps"] == BASE_RISK_RESERVE_BPS


def test_context_uses_closed_bar_only_and_flow_momentum_are_causal() -> None:
    frame = _frame()
    context = _context_at_trigger(frame, index=8, entry_index=2)
    assert context["closed_candle"] is True
    assert context["future_mfe_used"] is False
    assert context["flow_data_complete"] is True
    assert context["oi_data_complete"] is True
    assert context["momentum3_bps"] is not None
    assert _family_passes(context, "threshold_only") is True

