import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gaps_run as gr  # noqa: E402


def test_impact_walks_levels():
    book = dict(asks=[(100.0, 1.0), (101.0, 10.0)], bids=[(99.0, 1.0), (98.0, 10.0)], mid=99.5)
    bps, full = gr.impact_bps(book, "BUY", 150)
    vwap = 150 / (1 + 50 / 101)
    assert full and abs(bps - (vwap / 99.5 - 1) * 1e4) < 1e-9
    bps, full = gr.impact_bps(book, "SELL", 5000)
    assert not full  # deeper than the seen book: lower bound only


def test_bucket_cost_falls_back_to_nearest():
    tab = {1: 20.0, 2: 10.0}
    assert gr.bucket_cost(20e6, tab) == 0.002 and gr.bucket_cost(50e6, tab) == 0.001
    assert gr.bucket_cost(5e6, tab) == 0.002  # bucket 0 not measured -> nearest (1)
    assert gr.bucket_cost(np.nan, tab) == 0.002


def test_nl_book_costs_per_position():
    days = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    p = [dict(pnl=pd.Series(0.0, index=days[1:3]), how="time")]
    net, w = gr.nl_book_with_costs(p, days, [0.003], btc_side=0.0005)
    assert abs(net[days[1]] + 0.1 * 0.0035) < 1e-12 and abs(net[days[2]] + 0.1 * 0.0035) < 1e-12
    net, _ = gr.nl_book_with_costs(p, days, [0.003], keep=[False])
    assert (net == 0).all()


def test_b2_margin_ratio():
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    trio = pd.Series([0.0, -0.1, 0.05], index=idx)
    imin = pd.Series([-0.01, -0.2, -0.02], index=idx)
    gross = pd.Series([1.0, 1.0, 1.0], index=idx)
    r = gr.b2_account(trio, imin, gross)
    assert r["worst_intraday_day_pct"] == -20.0
    assert r["min_equity_over_maint_2x"] == round((1 - 0.4) / (0.02 * 2), 1)
    assert r["intraday_dd_pct"] <= -20.0
