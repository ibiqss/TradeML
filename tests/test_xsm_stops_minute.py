import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import xsm_stops_minute as xm  # noqa: E402


def bars(rows):
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def test_long_fill_mid_and_bound():
    m = bars([(100, 101, 99, 100), (96, 97, 90, 92)])  # stop 95: first crossing minute opens 96, low 90
    assert xm.minute_fill(m, 1, 95.0, "mid") == 95 - 0.5 * 5
    assert xm.minute_fill(m, 1, 95.0, "bound") == 90


def test_short_gap_fills_from_open():
    m = bars([(160, 170, 158, 165)])  # stop 150 gapped: a = open 160, high 170
    assert xm.minute_fill(m, -1, 150.0, "mid") == 165
    assert xm.minute_fill(bars([(100, 101, 99, 100)]), -1, 150.0, "mid") is None


def test_leg_matches_original_without_minutes():
    import smart_stops_study as ss
    idx = pd.date_range("2024-01-01", periods=7, freq="D", tz="UTC")
    k = pd.DataFrame(dict(open=[10, 10, 10, 10, 10, 10, 10], high=[11, 11, 16, 11, 11, 11, 11], low=[9] * 7, close=[10] * 7), index=idx, dtype=float)
    xm.STATE["mode"] = "daily"
    a = xm.leg(k, {}, idx[0], 7, -1.0, 0.05, None, 0.5)
    b = ss.simulate_leg_chandelier(k, {}, idx[0], 7, -1.0, 0.05, None, 0.5)
    assert a[1] == b[1] == "stop" and (a[0] - b[0]).abs().max() < 1e-12
