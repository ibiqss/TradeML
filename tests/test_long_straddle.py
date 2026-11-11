import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import long_straddle as ls  # noqa: E402

T0 = pd.Timestamp("2024-06-08 00:00", tz="UTC")


def trades(rows):
    return pd.DataFrame(rows, columns=["timestamp", "instrument_name", "direction", "price", "mark_price", "iv", "index_price"]).assign(timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True))


def test_quote_picks_expiry_nearest_three_days_and_uses_only_the_window():
    rows = [("2024-06-07 19:59", "BTC-11JUN24-70000-C", "buy", 0.03, 0.03, 99.0, 70000.0)]                       # before the window: ignored
    rows += [("2024-06-07 21:00", "BTC-11JUN24-70000-C", "buy", 0.0206, 0.02, iv, 70000.0) for iv in (50.0, 52.0, 60.0)]  # 3.33 days
    rows += [("2024-06-07 22:00", "BTC-10JUN24-70000-P", "sell", 0.02, 0.02, 40.0, 70000.0)] * 5              # 2.33 days: farther from 3
    rows += [("2024-06-07 22:30", "BTC-14JUN24-70000-P", "sell", 0.02, 0.02, 45.0, 70000.0)] * 9              # 6.33 days
    rows += [("2024-06-07 23:00", "BTC-11JUN24-80000-C", "buy", 0.001, 0.001, 90.0, 70000.0)]                 # strike outside the band
    rows += [("2024-06-07 23:59", "BTC-09JUN24-70000-C", "buy", 0.01, 0.01, 30.0, 70500.0)]                   # 1.33 days: too short, but gives the last index
    q = ls.quote(trades(rows), T0)
    assert q["expiry"] == pd.Timestamp("2024-06-11 08:00", tz="UTC") and q["iv"] == 52.0 and q["s0"] == 70500.0 and q["n_near"] == 3
    assert abs(q["buy_over_mark"] - 0.03) < 1e-9


def test_quote_needs_three_near_trades_and_breaks_ties_to_the_shorter_expiry():
    two = [("2024-06-07 21:00", "BTC-11JUN24-70000-C", "buy", 0.02, 0.02, 50.0, 70000.0)] * 2
    assert ls.quote(trades(two), T0) is None
    assert ls.quote(trades(two).iloc[:0], T0) is None
    assert sorted([T0 + pd.Timedelta(days=3.5), T0 + pd.Timedelta(days=2.5)], key=lambda x: (abs((x - T0).total_seconds() / 86400 - ls.TARGET_DTE), x))[0] == T0 + pd.Timedelta(days=2.5)


def test_settle_price_window():
    e = pd.Timestamp("2024-06-11 08:00", tz="UTC")
    d = trades([("2024-06-11 07:29", "X-11JUN24-1-C", "buy", 1, 1, 1.0, 100.0), ("2024-06-11 07:30", "X-11JUN24-1-C", "buy", 1, 1, 1.0, 200.0),
                ("2024-06-11 07:59", "X-11JUN24-1-C", "buy", 1, 1, 1.0, 400.0), ("2024-06-11 08:00", "X-11JUN24-1-C", "buy", 1, 1, 1.0, 900.0)])
    assert ls.settle_price(d, e) == 300.0 and math.isnan(ls.settle_price(d.iloc[:1], e))


def test_straddle_price_matches_the_small_vol_approximation():
    s0, iv, t = 70000.0, 50.0, 3 / 365
    approx = s0 * 0.5 * math.sqrt(t) * math.sqrt(2 / math.pi)  # ATM straddle ~ S sigma sqrt(T) sqrt(2 / pi)
    assert abs(ls.straddle_price(s0, iv, t) / approx - 1) < 1e-3
    assert ls.straddle_price(s0, 0.0, t) == 0.0


def test_result_by_hand():
    s0, st, iv, t = 100.0, 110.0, 80.0, 4 / 365
    prem = ls.straddle_price(s0, iv, t)
    leg = prem / 2
    cost = 2 * (min(0.0003 * 100, 0.125 * leg) + 0.03 * leg) + min(0.00015 * 110, 0.125 * 10)
    r = ls.result(s0, st, iv, t)
    assert abs(r["premium"] - prem / 100) < 1e-12 and r["payoff"] == 0.1 and abs(r["cost"] - cost / 100) < 1e-12
    assert abs(r["net"] - (10 - prem - cost) / 100) < 1e-12 and abs(r["roi"] - (10 - prem - cost) / (prem + cost)) < 1e-12
    flat = ls.result(s0, s0, iv, t)
    assert flat["payoff"] == 0 and abs(flat["roi"] + 1) < 1e-12                     # no move: the whole outlay is lost, never more
    assert ls.result(s0, st, iv, t, spread=0.06)["net"] < r["net"]
    assert ls.result(s0, 90.0, iv, t)["payoff"] == 0.1                               # direction does not matter


def test_entries_block_until_expiry():
    idx = pd.date_range("2024-06-01", periods=8, freq="D", tz="UTC")
    sig = pd.Series([True, True, True, True, True, False, True, True], index=idx)
    exp = np.array([idx[0] + pd.Timedelta(days=3, hours=8)] * 3 + [pd.NaT] + [idx[4] + pd.Timedelta(days=2, hours=8)] * 4, dtype=object)
    assert ls.entries(sig, exp) == [0, 4, 7]  # day 3 has no quote; day 6 is before the second expiry; day 7 is the first decision after it


def test_clustered_t_and_week_key():
    t = pd.DatetimeIndex(["2024-06-03", "2024-06-09", "2024-06-10"], tz="UTC")  # Monday, Sunday, next Monday
    k = ls.week_key(t)
    assert k[0] == k[1] and k[2] == k[0] + 1
    v = [0.01, 0.03, -0.01, 0.02]
    assert abs(ls.clustered_t(v, [0, 1, 2, 3]) - np.mean(v) / (math.sqrt(sum((x - np.mean(v)) ** 2 for x in v)) / 4)) < 1e-12
    assert abs(ls.clustered_t(v, [0, 0, 1, 1])) > 0 and math.isnan(ls.clustered_t([1, 2], [0, 1]))


def test_signals_and_decide():
    d = pd.DataFrame(dict(P_impulse=[0.9, 0.8, 0.1, np.nan], P_funding=[0.9, 0.1, 0.1, 0.9], P_volume=[0.1, 0.1, 0.85, 0.9], P_ivrv=[0.2, 0.21, np.nan, 0.0]))
    s = ls.signals(d)
    assert s["LS_IMPULSE"].tolist() == [True, True, False, False] and s["LS_TWO"].tolist() == [True, False, False, True] and s["LS_CHEAP"].tolist() == [True, False, False, True]
    ok = dict(n=40, mean_net=0.01, p=0.05, q=0.1, period_means=dict(half1=0.0, half2=0.01, test=0.02), mean_stress=0.001, coin_means=dict(BTC=0.01, ETH=0.0), random_p=0.1)
    assert ls.decide(**ok)[0] == "PAPER-IZLEME"
    for change in (dict(n=29), dict(p=0.11), dict(q=0.21), dict(mean_net=-0.01), dict(period_means=dict(half1=-0.001, half2=0.01, test=0.02)), dict(period_means=dict(half1=None, half2=0.01, test=0.02)),
                   dict(mean_stress=0.0), dict(coin_means=dict(BTC=0.01, ETH=-0.001)), dict(random_p=0.11)):
        assert ls.decide(**{**ok, **change})[0] == "RED"
