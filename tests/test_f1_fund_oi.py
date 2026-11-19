"""f1_fund_oi (plan analysis/reports/f1_fund_oi_confirm_20261119/PLAN_f1_fund_oi_confirm.md): timing, staleness, ties, causality."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_fund_oi as fo  # noqa: E402

T = pd.Timestamp("2026-01-10", tz="UTC")
DAYS = pd.DatetimeIndex([T])


def fund(rows):
    return pd.DataFrame(dict(t=pd.DatetimeIndex([T + pd.Timedelta(hours=h) for h, _ in rows]), rate=[r for _, r in rows]))


def oi(rows):
    return pd.DataFrame(dict(t=pd.DatetimeIndex([T + pd.Timedelta(hours=h) for h, _ in rows]), oi=[float(v) for _, v in rows]))


OK_OI = oi([(-25, 100), (-1, 110)])


def st(w, f, o, use=("fund", "oi")):
    return fo.status(pd.Series([w], index=DAYS), DAYS, f, o, use).iloc[0]


def test_confirmed_short_needs_positive_funding_and_rising_oi():
    assert st(-1.0, fund([(-8, 0.0001)]), OK_OI) == "CONF"
    assert st(-1.0, fund([(-8, -0.0001)]), OK_OI) == "UNCONF"
    assert st(1.0, fund([(-8, -0.0001)]), OK_OI) == "CONF"
    assert st(-1.0, fund([(-8, 0.0001)]), oi([(-25, 110), (-1, 100)])) == "UNCONF"
    assert st(0.0, fund([(-8, 0.0001)]), OK_OI) == "ZERO"


def test_timing_staleness_and_ties_are_indeterminate():
    assert st(-1.0, fund([(-0.5, 0.0001)]), OK_OI) == "INDET"  # paid after t - 1h: not known yet
    assert st(-1.0, fund([(-14, 0.0001)]), OK_OI) == "INDET"  # 13h before t - 1h: stale
    assert st(-1.0, fund([(-8, 0.0)]), OK_OI) == "INDET"
    assert st(-1.0, fund([(-8, 0.0001)]), oi([(-25, 100), (-1, 100)])) == "INDET"  # tie
    assert st(-1.0, fund([(-8, 0.0001)]), oi([(-25, 100), (-4, 110)])) == "INDET"  # OI at t - 1h older than 2h
    assert st(-1.0, fund([(-8, -0.0001)]), OK_OI, use=("oi",)) == "CONF"  # OI-only ignores funding


def test_future_data_does_not_change_the_decision():
    f = fund([(-8, 0.0001), (0, -0.01), (8, -0.01)])
    o = oi([(-25, 100), (-1, 110), (0, 1), (2, 1)])
    assert st(-1.0, f, o) == "CONF"
    assert fo.mult(pd.Series(["CONF", "UNCONF", "INDET", "ZERO"])).tolist() == [1.0, 0.5, 1.0, 1.0]
    assert np.isnan(fo.last_known(o["t"], o["oi"].to_numpy(), pd.DatetimeIndex([T - pd.Timedelta(hours=40)]), fo.OI_MAX_AGE)[0])
