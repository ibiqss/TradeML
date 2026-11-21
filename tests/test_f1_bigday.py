import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_bigday as fb  # noqa: E402


def test_macro_marks_the_held_day(tmp_path):
    pd.DataFrame(dict(release_utc=["2024-03-12T12:30:00Z", "2024-03-20T18:00:00Z"])).to_csv(tmp_path / "e.csv", index=False)
    days = pd.date_range("2024-03-10", periods=15, freq="D", tz="UTC")
    m = fb.macro_mult(days, tmp_path / "e.csv")
    assert m[pd.Timestamp("2024-03-12", tz="UTC")] == 1.5 and m[pd.Timestamp("2024-03-20", tz="UTC")] == 1.5
    assert m[pd.Timestamp("2024-03-11", tz="UTC")] == 1.0 and m.sum() == 15 + 1.0


def test_impulse_uses_only_past_prices():
    t = pd.date_range("2024-01-01", periods=24 * 120, freq="h", tz="UTC")
    p = pd.Series(100 * np.exp(np.random.default_rng(0).normal(0, 0.005, len(t)).cumsum()), index=t)
    days = pd.date_range("2024-03-01", periods=40, freq="D", tz="UTC")
    a = fb.impulse(p, days)
    q = p.copy()
    q[q.index > days[20]] *= 3  # a jump after day 20 must not change days up to day 20
    b = fb.impulse(q, days)
    assert a[:days[20]].equals(b[:days[20]]) and b[days[21]] > a[days[21]]
