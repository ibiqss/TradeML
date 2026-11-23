import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import xsm_volscale as xv  # noqa: E402


def _series(n=400, seed=0):
    idx = pd.date_range("2023-01-01", periods=n, freq="D", tz="UTC")
    return pd.Series(np.random.default_rng(seed).normal(0.001, 0.02, n), index=idx)


def test_scale_uses_only_past_returns():
    E = _series()
    a = xv.scale(E, 0.02)
    F = E.copy()
    F.iloc[300:] *= 5  # a shock from day 300 on must not change scales applied up to day 300
    b = xv.scale(F, 0.02)
    assert a.iloc[:301].equals(b.iloc[:301])
    assert not a.iloc[301:].equals(b.iloc[301:])


def test_scale_is_weekly_bounded_and_one_before_window():
    E = _series()
    s = xv.scale(E, 0.02)
    assert (s.iloc[:xv.WIN + 1] == 1.0).all()
    assert s.between(0, xv.CAP).all()
    changes = s.diff().fillna(0) != 0
    assert (s.index[changes].weekday == 0).all()  # set on Sunday, first applied on Monday's accrual
