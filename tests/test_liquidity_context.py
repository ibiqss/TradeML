# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.liquidity_context import add_liquidity_context, build_liquidity_context_readiness_report  # noqa: E402


def _ohlcv(n: int = 160) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    close = np.linspace(100.0, 110.0, n)
    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 100.0),
        }
    )


def test_previous_day_levels_are_shifted_and_causal():
    raw = _ohlcv(192)
    raw.loc[raw["timestamp"].dt.date == pd.Timestamp("2026-01-01").date(), "high"] = 120.0
    raw.loc[raw["timestamp"].dt.date == pd.Timestamp("2026-01-01").date(), "low"] = 80.0

    out = add_liquidity_context(raw)
    second_day = out.loc[pd.Timestamp("2026-01-02 00:00:00")]

    assert second_day["prev_day_high"] == pytest.approx(120.0)
    assert second_day["prev_day_low"] == pytest.approx(80.0)
    assert pd.isna(out.loc[pd.Timestamp("2026-01-01 12:00:00"), "prev_day_high"])


def test_session_so_far_excludes_current_bar():
    raw = _ohlcv(20)
    raw.loc[0, "high"] = 101.0
    raw.loc[1, "high"] = 105.0
    raw.loc[2, "high"] = 103.0

    out = add_liquidity_context(raw)

    assert pd.isna(out.iloc[0]["session_high_so_far"])
    assert out.iloc[1]["session_high_so_far"] == pytest.approx(101.0)
    assert out.iloc[2]["session_high_so_far"] == pytest.approx(105.0)


def test_confirmed_swing_level_is_delayed_until_confirmation():
    raw = _ohlcv(20)
    raw["high"] = 100.0
    raw.loc[5, "high"] = 110.0

    out = add_liquidity_context(raw, swing_left=2, swing_right=2)

    assert pd.isna(out.iloc[7]["last_swing_high"])
    assert out.iloc[8]["last_swing_high"] == pytest.approx(110.0)


def test_last_bar_change_does_not_change_prior_liquidity_context():
    raw = _ohlcv(120)
    base = add_liquidity_context(raw)
    changed = raw.copy()
    changed.loc[changed.index[-1], ["high", "low", "close"]] = [999.0, 1.0, 500.0]
    after = add_liquidity_context(changed)

    cols = [col for col in base.columns if col.startswith("prev_") or col.startswith("prior_") or col.startswith("last_swing")]
    pd.testing.assert_frame_equal(base[cols].iloc[:-1], after[cols].iloc[:-1])


def test_liquidity_context_readiness_passes_after_warmup():
    raw = _ohlcv(420)
    out = add_liquidity_context(raw)
    report = build_liquidity_context_readiness_report(out)

    assert report["status"] == "PASS"
    assert report["infinite_values"] == 0
    assert "nearest_liquidity_level_type" in out.columns

