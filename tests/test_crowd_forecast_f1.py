"""Checks of tools/crowd_forecast_f1.py (2026-11-09): tercile thresholds use only strictly earlier dates and split new values evenly."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_forecast_f1 as ff  # noqa: E402


def frame(values, step=2):
    return pd.DataFrame(dict(date=pd.date_range("2024-01-01", periods=len(values), freq=f"{step}D", tz="UTC").tz_localize(None), value=values))


def test_needs_enough_earlier_entries():
    lab = ff.tercile_labels(frame(np.arange(40, dtype=float)))
    assert (lab.iloc[:ff.MIN_ENTRIES] == "missing").all() and lab.iloc[ff.MIN_ENTRIES] != "missing"


def test_thresholds_come_from_the_past_only():
    rng = np.random.default_rng(1)
    v = rng.normal(size=120)
    a = ff.tercile_labels(frame(v))
    w = v.copy()
    w[100:] += 50.0
    assert (ff.tercile_labels(frame(w)).iloc[:100] == a.iloc[:100]).all()


def test_same_date_entries_do_not_see_each_other():
    d = list(pd.date_range("2024-01-01", periods=40, freq="D"))
    e = pd.DataFrame(dict(date=d + [d[-1] + pd.Timedelta(days=1)] * 2, value=list(np.arange(40.0)) + [100.0, -100.0]))
    assert list(ff.tercile_labels(e).iloc[-2:]) == ["high", "low"]


def test_split_is_about_even_on_stationary_values():
    rng = np.random.default_rng(2)
    lab = ff.tercile_labels(frame(rng.normal(size=600), step=1))
    s = lab[lab != "missing"].value_counts(normalize=True)
    assert all(abs(s[g] - 1 / 3) < 0.05 for g in ("low", "mid", "high"))
