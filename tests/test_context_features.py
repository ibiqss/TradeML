# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.context_features import (  # noqa: E402
    add_correlation_context,
    add_delta_context,
    add_vwap_context,
    order_book_imbalance,
    summarize_agg_trades,
)


def _df(n=120, start=100.0):
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    close = np.linspace(start, start + 10.0, n)
    return pd.DataFrame(
        {
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(n, 100.0),
            "taker_buy_volume": np.full(n, 60.0),
        },
        index=idx,
    )


def test_vwap_and_delta_context_add_expected_columns():
    df = add_delta_context(add_vwap_context(_df(), window=24), window=24)

    for col in ["vwap", "vwap_dev_pct", "vwap_z", "delta", "delta_ratio", "cvd", "cvd_window", "cvd_slope"]:
        assert col in df.columns
    assert df["delta"].dropna().iloc[-1] == pytest.approx(20.0)
    assert df["delta_ratio"].dropna().iloc[-1] == pytest.approx(0.2)


def test_correlation_context_tracks_reference_returns():
    base = _df()
    ref = _df(start=200.0)
    out = add_correlation_context(base, {"BTC": ref}, window=24)

    assert "corr_btc" in out.columns
    assert out["corr_btc"].dropna().iloc[-1] > 0.99


def test_order_book_imbalance_positive_when_bids_dominate():
    metrics = order_book_imbalance(
        bids=[[99.0, 10.0], [98.5, 8.0]],
        asks=[[100.0, 1.0], [100.5, 1.0]],
        levels=2,
    )

    assert metrics["imbalance"] > 0
    assert metrics["spread_bps"] > 0


def test_summarize_agg_trades_uses_buyer_is_maker_side():
    summary = summarize_agg_trades(
        [
            {"p": "100", "q": "2", "m": False},
            {"p": "101", "q": "1", "m": True},
        ]
    )

    assert summary["buy_notional"] == pytest.approx(200.0)
    assert summary["sell_notional"] == pytest.approx(101.0)
    assert summary["delta_ratio"] > 0
