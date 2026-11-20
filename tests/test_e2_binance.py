import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import e2_binance as eb  # noqa: E402


def test_symbol_mapping():
    assert eb.binance_symbol("DOGE") == "DOGEUSDT" and eb.binance_symbol("kPEPE") == "1000PEPEUSDT"


def test_price_at_nearest_hour_open():
    idx = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    px = pd.Series([10.0, 11.0, 12.0, 13.0], index=idx)
    t = pd.DatetimeIndex([pd.Timestamp("2026-01-01 00:05", tz="UTC"), pd.Timestamp("2026-01-01 01:40", tz="UTC")])
    assert px.pipe(eb.price_at, t).tolist() == [10.0, 12.0]


def test_funding_between_half_open_interval():
    fu = pd.Series([0.001, 0.002, 0.003], index=pd.DatetimeIndex(["2026-01-01 00:00", "2026-01-01 08:00", "2026-01-01 16:00"], tz="UTC"))
    t0 = pd.DatetimeIndex(["2026-01-01 00:00", "2026-01-01 00:05"], tz="UTC")
    t1 = pd.DatetimeIndex(["2026-01-01 08:00", "2026-01-02 00:05"], tz="UTC")
    assert np.allclose(eb.funding_between(fu, t0, t1), [0.002, 0.005])  # (t0, t1]: the 00:00 payment is excluded in the first row


def test_daily_metrics_uses_past_24h_only():
    t = pd.date_range("2026-01-01", "2026-01-03", freq="5min", tz="UTC")
    m = pd.DataFrame(dict(count_long_short_ratio=np.where(t < pd.Timestamp("2026-01-02", tz="UTC"), 1.0, np.e),
                          sum_toptrader_long_short_ratio=1.0, sum_open_interest_value=1e7), index=t)
    days = pd.DatetimeIndex(["2026-01-02", "2026-01-03"], tz="UTC")
    d = eb.daily_metrics(m, days)
    assert abs(d["lc"].iloc[0] - 1 / 288) < 1e-9  # only the 00:00 row of day 2 is e
    assert abs(d["lc"].iloc[1] - 1.0) < 1e-9
