import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import new_listing_study as nl  # noqa: E402

T0 = pd.Timestamp("2024-01-01", tz="UTC")


def bars(opens, highs=None, closes=None, qv=20e6):
    idx = pd.date_range(T0, periods=len(opens), freq="D")
    o = np.asarray(opens, float)
    c = np.asarray(closes if closes is not None else list(o[1:]) + [o[-1]], float)
    h = np.asarray(highs if highs is not None else np.maximum(o, c), float)
    return pd.DataFrame(dict(open=o, high=h, low=np.minimum(o, c), close=c, quote_volume=qv), index=idx)


def test_stop_intraday_and_gap():
    btc = bars([100] * 10)
    coin = bars([10, 10, 10, 10], highs=[10, 16, 10, 10])
    p = nl.position(coin, btc, {}, {}, T0, 3)
    assert p["how"] == "stop" and len(p["pnl"]) == 2
    assert abs(p["pnl"].iloc[1] - (-(15 / 10 - 1))) < 1e-12  # filled at entry x 1.5
    gap = bars([10, 10, 20, 20], highs=[10, 12, 20, 20], closes=[10, 12, 20, 20])
    p = nl.position(gap, btc, {}, {}, T0, 3)
    assert p["how"] == "stop" and len(p["pnl"]) == 3 and abs(p["pnl"].iloc[2] - (-(20 / 12 - 1))) < 1e-12  # gap open beyond the stop fills at the open


def test_delist_and_funding_sign():
    btc = bars([100] * 10)
    coin = bars([10, 9, 8])
    fc = pd.Series([0.001] * 3, index=coin.index)
    p = nl.position(coin, btc, fc, {}, T0, 5)
    assert p["how"] == "delist" and len(p["pnl"]) == 3
    assert abs(p["pnl"].iloc[0] - (0.1 + 0.001)) < 1e-12  # short earns the drop and positive funding


def test_daily_funding_window():
    r = pd.Series([1.0, 2.0, 4.0], index=pd.DatetimeIndex(["2024-01-01 08:00", "2024-01-02 00:00", "2024-01-02 08:00"], tz="UTC"))
    d = nl.daily_funding(r)
    assert d[T0] == 3.0 and d[T0 + nl.DAY] == 4.0  # settlement at 00:00 belongs to the day that just ended


def test_book_costs_and_cap():
    days = pd.date_range(T0, periods=6, freq="D")
    p = dict(pnl=pd.Series(0.0, index=days[1:3]), how="time")
    net, n = nl.book([p], days)
    side = nl.COIN_SIDE + nl.BTC_SIDE
    assert abs(net[days[1]] + nl.SLOT * side) < 1e-12 and abs(net[days[2]] + nl.SLOT * side) < 1e-12 and net[days[3]] == 0
    many = [dict(pnl=pd.Series(0.01, index=days[:2]), how="time") for _ in range(20)]
    net, n = nl.book(many, days)
    assert n[days[0]] == 20 and abs(net[days[0]] - (0.01 - side)) < 1e-12  # 20 x 1/20 weight, entry cost on total weight 1


def test_relisting_dedupe():
    K = {"BTCUSDT": bars([1] * 3), "PEPEUSDT": bars([1] * 3), "POLUSDT": bars([1] * 3)}
    late = bars([1] * 3)
    late.index = late.index + pd.Timedelta(days=30)
    K["1000PEPEUSDT"] = late
    ev = nl.listing_events(K)
    assert ev["1000PEPEUSDT"]["excluded"] == "relisted" and ev["POLUSDT"]["excluded"] == "renamed" and ev["PEPEUSDT"]["excluded"] is None


def test_month_block_p():
    assert nl.month_block_p(np.ones(50), np.repeat(np.arange(10), 5)) == 0.0
    assert nl.month_block_p(-np.ones(50), np.repeat(np.arange(10), 5)) == 1.0
