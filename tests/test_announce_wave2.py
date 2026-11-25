import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import announce_wave2 as w2  # noqa: E402

UTC = "UTC"


def hframe(start, prices):
    idx = pd.date_range(start, periods=len(prices), freq="h", tz=UTC)
    p = np.asarray(prices, float)
    return pd.DataFrame(dict(open=p, high=p, low=p, close=p, volume=1.0, quote_volume=1.0), index=idx)


def test_funding_hourly_equivalent_and_rules():
    raw = pd.Series([-0.002, -0.004, -0.0005], index=pd.DatetimeIndex(["2025-01-01 00:00", "2025-01-01 04:00", "2025-01-01 05:00"], tz=UTC))
    fh = w2.funding_hourly(raw)
    assert np.allclose(fh["per_hour"], [-0.002 / 8, -0.001, -0.0005])
    assert not w2.k_skip(fh, pd.Timestamp("2025-01-01 03:00", tz=UTC))  # last -0.00025/h
    assert w2.k_skip(fh, pd.Timestamp("2025-01-01 04:30", tz=UTC))  # last -0.001/h
    # entry 01:00: first settlement at the limit is 04:00 -> exit at the 05:00 open = 4 hours
    assert w2.k_exit_hours(fh, pd.Timestamp("2025-01-01 01:00", tz=UTC), 72) == 4
    assert w2.k_exit_hours(None, pd.Timestamp("2025-01-01 01:00", tz=UTC), 72) == 72


def test_stop_fill_gap_and_cross():
    idx = pd.date_range("2025-01-01", periods=5, freq="min", tz=UTC)
    m1 = pd.DataFrame(dict(open=[100, 100, 120, 160, 150], high=[101, 125, 130, 170, 150], close=[100, 118, 128, 165, 150]), index=idx)
    t, px = w2.stop_fill(m1, idx[0], idx[-1], 100.0, 0.20)  # crosses inside bar 1, close 118 < 120 -> level
    assert t == idx[1] + pd.Timedelta(minutes=1) and abs(px - 120 * 1.005) < 1e-9
    t, px = w2.stop_fill(m1, idx[0], idx[-1], 100.0, 0.50)  # bar 3 opens 160 above 150 -> open
    assert t == idx[3] + pd.Timedelta(minutes=1) and abs(px - 160 * 1.005) < 1e-9
    assert w2.stop_fill(m1, idx[0], idx[-1], 100.0, 1.0) is None


def test_stop_trade_caps_loss():
    c = hframe("2025-01-01", [100.0] * 2 + [400.0] * 20)
    b = hframe("2025-01-01", [50.0] * 30)
    idx = pd.date_range("2025-01-01", periods=22 * 60, freq="min", tz=UTC)
    m1 = pd.DataFrame(dict(open=100.0, high=100.0, close=100.0), index=idx)
    m1.loc[idx[90]:, ["open", "high", "close"]] = 400.0
    m1.loc[idx[89], ["high", "close"]] = [160.0, 140.0]
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz=UTC))
    tr = w2.stop_trade(c, m1, b, None, empty, c.index[0], 10, 8e-4, 0.5, delist=True)
    assert tr["stopped"] and abs(tr["coin"] + (150 * 1.005 / 100 - 1)) < 1e-9
    base = w2.ae.trade(c, b, None, empty, c.index[0], 10, 8e-4, delist=True)
    assert base["coin"] < -2.9
