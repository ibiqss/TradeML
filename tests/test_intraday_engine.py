"""Deterministic checks of the 5m strategy-lab simulator (tools/intraday_engine.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import intraday_engine as ie  # noqa: E402


def frame(o, h, l, c, fund=None):
    idx = pd.date_range("2024-01-01", periods=len(o), freq="5min", tz="UTC")
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c, atr14=np.ones(len(o)), fund_rate=np.zeros(len(o)) if fund is None else fund), index=idx)


def sig(n, at, sd=1.0):
    s = np.zeros(n)
    s[at] = sd
    return s


def test_entry_next_open_and_time_exit():
    f = frame([100, 101, 102, 103, 104], [100, 101, 102, 103, 104], [100, 101, 102, 103, 104], [100, 101, 102, 103, 104])
    t = ie.simulate(f, sig(5, 0), max_hold=2, taker=0, maker=0)
    assert len(t) == 1 and t.entry_px[0] == 101 and t.exit_px[0] == 102 and t.reason[0] == "time"


def test_stop_wins_when_stop_and_target_in_same_bar():
    f = frame([100, 100, 100], [100, 103, 100], [100, 97, 100], [100, 100, 100])
    n = 3
    t = ie.simulate(f, sig(n, 0), stop_px=np.full(n, 98.0), tgt_px=np.full(n, 102.0), max_hold=5, taker=0, maker=0)
    assert t.reason[0] == "stop" and t.exit_px[0] == 98


def test_gap_through_stop_fills_at_open():
    f = frame([100, 100, 95, 95], [100, 100, 95, 95], [100, 99.5, 94, 95], [100, 100, 95, 95])
    n = 4
    t = ie.simulate(f, sig(n, 0), stop_px=np.full(n, 99.0), max_hold=5, taker=0, maker=0)
    assert t.reason[0] == "stop" and t.exit_px[0] == 95


def test_short_target_uses_maker_cost_and_funding_sign():
    fund = np.array([0, 0.001, 0, 0, 0])
    f = frame([100, 100, 100, 99, 99], [100, 100, 100, 99, 99], [100, 100, 100, 97, 99], [100, 100, 100, 98, 99], fund)
    t = ie.simulate(f, sig(5, 0, -1.0), tgt_px=np.full(5, 98.0), max_hold=10, taker=0.001, maker=0.0002)
    assert t.reason[0] == "target" and t.exit_px[0] == 98
    assert abs(t.cost[0] - (0.001 + 0.0002 - 0.001)) < 1e-12  # short receives positive funding


def test_trailing_stop_ratchets():
    c = [100, 100, 102, 104, 103, 101]
    f = frame(c, [x + 0.5 for x in c], [x - 0.5 for x in c], c)
    t = ie.simulate(f, sig(6, 0), trail_mult=2.0, max_hold=20, taker=0, maker=0)
    assert t.reason[0] == "stop" and t.exit_px[0] == 101  # trail 104 - 2 * atr = 102, bar opens 101 below it -> gap fill


def test_one_position_per_coin():
    c = [100] * 8
    f = frame(c, c, c, c)
    s = np.ones(8)
    t = ie.simulate(f, s, max_hold=3, taker=0, maker=0)
    assert (t.entry_t.diff().dropna() >= pd.Timedelta(minutes=15)).all()
