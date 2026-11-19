import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hl_alt_crowd as h  # noqa: E402

DAY = 86_400_000


def test_snapshot_rows_price_small_whale():
    d = pd.DataFrame(dict(market=["A", "A", "A", "B"], size=[2.0, -1.0, 4.0, 0.0], notional=[20.0, -10.0, 40.0, 5.0],
                          account_value=[500.0, 2e6, 5e4, 10.0]))
    g = h.snapshot_rows(d, 123).set_index("market")
    assert list(g.index) == ["A"]  # zero size dropped
    a = g.loc["A"]
    assert a.price == 10 and a.disp == 0
    assert a.sl == 60 and a.ss == 0 and a.cl == 2 and a.cs == 0
    assert a.ws == 10 and a.wl == 0 and a.oi == 35 and a.ms == 123


def test_universe_excludes_majors_and_prefixed():
    assert h.universe_markets(["BTC", "ETH", "SOL", "xyz:GOLD", "io:X", "DOGE"]) == ["DOGE"]


def test_returns_gap_filter():
    idx = np.array([0, DAY, 2 * DAY, 4 * DAY])
    p = pd.DataFrame({"A": [100.0, 110.0, 121.0, 100.0]}, index=idx)
    r = h.returns(p)["A"]
    assert np.isclose(r.iloc[0], 0.1) and np.isclose(r.iloc[1], 0.1)
    assert np.isnan(r.iloc[2]) and np.isnan(r.iloc[3])  # 48 h gap, last row


def test_zscore_excludes_current_value():
    s = pd.Series([0.0, 1.0] * 20 + [100.0])
    z = h.zscore(s, win=40, mn=30)
    assert z.iloc[-1] > 50  # the spike itself is not in its own window
    assert z.iloc[:30].isna().all()


def test_quintile_weights_sides_and_minimum():
    idx = [0, 1]
    sc = pd.DataFrame(np.tile(np.arange(20.0), (2, 1)), index=idx, columns=[f"c{i}" for i in range(20)])
    ok = pd.DataFrame(True, index=idx, columns=sc.columns)
    ok.iloc[1, 6:] = False  # only 6 eligible -> flat
    w = h.quintile_weights(sc, ok)
    assert np.isclose(w.iloc[0].clip(lower=0).sum(), 0.5) and np.isclose(w.iloc[0].clip(upper=0).sum(), -0.5)
    assert w.iloc[0]["c0"] > 0 and w.iloc[0]["c19"] < 0  # lowest score long, highest short
    assert (w.iloc[1] == 0).all()


def test_book_lag_cost_and_missing_leg():
    idx = list(range(5))
    w = pd.DataFrame({"A": [0.25, 0.25, 0, 0, 0], "B": [0.125, 0.125, 0, 0, 0], "C": [0.125, 0.125, 0, 0, 0], "D": [-0.5, -0.5, 0, 0, 0]}, index=idx, dtype=float)
    r = pd.DataFrame({"A": [0.0, 0, 0.10, np.nan, 0], "B": [0.0, 0, 0.0, 0.02, 0], "C": [0.0, 0, 0.0, 0.02, 0], "D": [0.0, 0, 0.0, 0.0, 0]}, index=idx)
    b = h.book(w, r, lag=2, cost=0.0)
    assert np.isclose(b.loc[2, "gross"], 0.025)  # decided at 0, earns r[2]
    assert np.isclose(b.loc[3, "gross"], 0.01)  # A missing -> B, C rescaled to 0.25 each (side total 0.5)
    assert not b.loc[0, "active"] and b.loc[2, "active"]
    bc = h.book(w, r, lag=2, cost=1e-3)
    assert np.isclose(b.loc[2, "gross"] - bc.loc[2, "net"], 1e-3 * 1.0)  # first held book: turnover 1


def test_residual_removes_price_component():
    rng = np.random.default_rng(0)
    cols = [f"c{i}" for i in range(30)]
    past = [pd.DataFrame(rng.normal(size=(3, 30)), columns=cols) for _ in range(3)]
    z = past[1].rank(axis=1, pct=True) * 3  # z fully explained by the 7-day return rank
    ok = pd.DataFrame(True, index=z.index, columns=cols)
    e = h.residual(z, past, ok)
    assert np.allclose(e.to_numpy(), 0, atol=1e-9)


def test_bh_monotone():
    q = h.bh([0.01, 0.04, 0.5])
    assert q[0] <= q[1] <= q[2] and np.isclose(q[2], 0.5)


def test_wide_calendar_grid_makes_holes_nan_and_lag_counts_days():
    ms = [5 * 60_000, DAY + 5 * 60_000, 4 * DAY + 7 * 60_000]  # day 2 and 3 missing
    P = pd.DataFrame(dict(ms=ms, market="A", price=[100.0, 110.0, 120.0]))
    w = h.wide(P, "price")
    assert list(w.index) == [0, DAY, 2 * DAY, 3 * DAY, 4 * DAY]
    assert w["A"].isna().tolist() == [False, False, True, True, False]
    r = h.returns(w, h.snapshot_ms(P))["A"]
    assert np.isclose(r.iloc[0], 0.1) and r.iloc[1:].isna().all()  # no return across the hole
