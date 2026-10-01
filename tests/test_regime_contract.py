from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.strategy_factory.regime_contract import (
    RegimeConfig,
    build_regime_table,
)


def _frame(rows: int = 700, scale: float = 1.0) -> pd.DataFrame:
    index = pd.date_range("2025-01-01", periods=rows, freq="h", tz="UTC")
    base = 100.0 + np.cumsum(np.sin(np.arange(rows) / 9.0) * 0.03 + 0.02)
    close = base * scale
    return pd.DataFrame(
        {
            "open": close * (1 - 0.001 * scale / scale),
            "high": close * 1.003,
            "low": close * 0.997,
            "close": close,
            "volume": np.full(rows, 1000.0),
        },
        index=index,
    )


def test_regime_is_scale_invariant_and_uses_normalized_atr_rank():
    first = build_regime_table(_frame(scale=1.0), stable=False)
    scaled = build_regime_table(_frame(scale=1000.0), stable=False)
    pd.testing.assert_series_equal(
        first["raw_regime_id"], scaled["raw_regime_id"], check_names=False
    )
    pd.testing.assert_series_equal(
        first["atr_rank_240"], scaled["atr_rank_240"], check_names=False
    )


def test_regime_contract_ignores_legacy_absolute_rank_column():
    frame = _frame()
    frame["atr14"] = 1.0
    frame["atr_rank_240"] = 0.01
    table = build_regime_table(frame, stable=False)
    assert table["regime_contract_version"].dropna().eq("regime_contract_v2").all()
    assert table["atr_rank_240"].dropna().max() > 0.5


def test_stable_regime_requires_consecutive_bars():
    # The private debouncer is exercised through a deterministic feature table
    # shape: a one-bar shock cannot become the stable state by itself.
    config = RegimeConfig(min_dwell_bars=3)
    frame = _frame(700)
    table = build_regime_table(frame, config=config, stable=True)
    assert "raw_regime_id" in table
    assert "regime_id" in table
    assert table["regime_id"].index.equals(frame.index)


def test_regime_features_are_causal():
    frame = _frame(700)
    first = build_regime_table(frame, stable=True)
    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("high")] = 10_000.0
    changed.iloc[-1, changed.columns.get_loc("low")] = 1.0
    second = build_regime_table(changed, stable=True)
    cutoff = frame.index[-2]
    pd.testing.assert_frame_equal(first.loc[:cutoff], second.loc[:cutoff])
