# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.residual_alpha import (  # noqa: E402
    build_residual_frame,
    generate_residual_mean_reversion_signals,
)


def _market_frames(rows: int = 220):
    index = pd.date_range("2026-01-01", periods=rows, freq="1h", tz="UTC")
    trend = np.linspace(0, 0.08, rows)
    btc_close = 100 * np.exp(trend + 0.002 * np.sin(np.arange(rows) / 7))
    eth_close = 80 * np.exp(trend * 1.1 + 0.002 * np.cos(np.arange(rows) / 8))
    alpha = np.zeros(rows)
    alpha[-30] = -0.08
    alpha[-29] = -0.065
    alpha[-28] = -0.055
    sol_close = 50 * np.exp(0.6 * np.log(btc_close / 100) + 0.4 * np.log(eth_close / 80) + alpha)

    def frame(close):
        return pd.DataFrame(
            {
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": np.full(rows, 1000.0),
            },
            index=index,
        )

    sol = frame(sol_close)
    sol["atr_regime_bucket"] = "normal"
    sol["close_location_pct"] = 0.60
    return sol, frame(btc_close), frame(eth_close)


def test_residual_frame_is_causal_for_past_rows():
    sol, btc, eth = _market_frames()
    base = build_residual_frame(sol, btc, eth, beta_window=48, z_window=48, min_periods=24)

    changed = sol.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] *= 1.20
    changed_residual = build_residual_frame(changed, btc, eth, beta_window=48, z_window=48, min_periods=24)

    pd.testing.assert_series_equal(
        base["residual_z"].iloc[:-2],
        changed_residual["residual_z"].iloc[:-2],
        check_names=False,
    )


def test_residual_mean_reversion_generates_long_after_negative_turn():
    sol, btc, eth = _market_frames()
    residual = build_residual_frame(sol, btc, eth, beta_window=48, z_window=48, min_periods=24)

    signals = generate_residual_mean_reversion_signals(residual, entry_z=2.0, turn_delta=0.10)

    assert "LONG" in set(signals.dropna())
    last_long_ts = signals[signals == "LONG"].index[-1]
    assert residual.loc[last_long_ts, "residual_z"] < -2.0
    assert residual.loc[last_long_ts, "residual_z_delta"] > 0.0
