import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_etf as fe  # noqa: E402

IDX = pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC")


def test_multiplier_half_when_etf_on_crowd_side():
    w = pd.Series([1.0, 1.0, -0.5, 0.0], index=IDX)  # F1 long = crowd short
    sc = pd.Series([-2.0, 3.0, 1.0, -1.0], index=IDX)  # ETF selling (crowd side), buying, buying while crowd long, F1 flat
    m, on = fe.multiplier(w, sc)
    assert m.tolist() == [0.5, 1.0, 0.5, 1.0] and on.tolist() == [True, False, True, False]


def test_at_decision_respects_known_time_and_age():
    z = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-01-01 13:00", "2026-01-02 13:00"], tz="UTC"))
    days = pd.date_range("2026-01-01", periods=8, freq="D", tz="UTC")
    d = fe.at_decision(z, days)
    assert np.isnan(d.iloc[0]) and d.iloc[1] == 1.0 and d.iloc[2] == 2.0
    assert d.iloc[5] == 2.0 and np.isnan(d.iloc[6])  # older than 4 days -> missing


def test_resid_causal_uses_only_past_rows():
    x = pd.Series(np.arange(100.0))
    y = 2 * x + 1
    y.iloc[-1] = 1000.0  # shock on the last row does not enter its own fit
    r = fe.resid_causal(y, x, win=50, mn=20)
    assert np.isnan(r.iloc[10]) and abs(r.iloc[50]) < 1e-6
    assert abs(r.iloc[-1] - (1000 - (2 * 99 + 1))) < 1e-6


def test_etf_z_excludes_current():
    e = pd.Series([1.0, -1.0] * 40 + [50.0])
    z = fe.etf_z(e, n=1, win=60, mn=30)
    assert z.iloc[-1] > 20
