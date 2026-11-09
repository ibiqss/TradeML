import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import carry_study as c  # noqa: E402

DAYS = pd.date_range("2023-01-01", periods=8, freq="D", tz="UTC")


def test_hysteresis_enters_and_exits_on_its_own_levels():
    x = pd.Series([0.05, 0.12, 0.06, 0.01, -0.01, 0.09, 0.2, np.nan], index=DAYS)
    assert c.hysteresis(x, 0.10, 0.0).tolist() == [0, 1, 1, 1, 0, 0, 1, 1]


def test_hysteresis_starts_flat_on_unknown_values():
    x = pd.Series([np.nan, np.nan, 0.2, np.nan, np.nan, np.nan, np.nan, np.nan], index=DAYS)
    assert c.hysteresis(x, 0.1, 0.0).tolist() == [0, 0, 1, 1, 1, 1, 1, 1]


def test_hysteresis_does_not_use_later_values():
    a = pd.Series([0.2, 0.05, 0.05, -0.1, 0.05, 0.05, 0.05, 0.05], index=DAYS)
    b = a.copy()
    b.iloc[5:] = 9.0
    assert c.hysteresis(a, 0.1, 0.0).iloc[:5].tolist() == c.hysteresis(b, 0.1, 0.0).iloc[:5].tolist()


def test_annual_funding_scale():
    idx = pd.date_range("2023-01-01", periods=400, freq="h", tz="UTC")
    x = c.annual_funding(pd.Series(0.0001, index=idx), pd.DatetimeIndex([idx[300]]))
    assert abs(x.iloc[0] - 0.0001 * 168 * 365 / 7) < 1e-12


def test_entries_counts_starts_only():
    assert c.entries(pd.Series([0, 1, 1, 0, 1, 0, 1, 1], index=DAYS)) == 3
    assert c.entries(pd.Series([1, 1, 0, 0, 0, 0, 0, 0], index=DAYS)) == 1


def test_margin_breaches_once_per_episode():
    idx = pd.date_range("2023-01-01", periods=7, freq="h", tz="UTC")
    p = pd.Series([100.0, 120, 140, 150, 100, 100, 140], index=idx)
    h = pd.Series([1.0, 1, 1, 1, 0, 1, 1], index=idx)
    assert c.margin_breaches(p, h, leverage=3.0) == 2


def test_margin_breach_needs_the_full_distance():
    idx = pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")
    assert c.margin_breaches(pd.Series([100.0, 120, 130], index=idx), pd.Series(1.0, index=idx), leverage=3.0) == 0
