"""f1_fuel (plan analysis/reports/f1_fuel_20261119/PLAN_f1_fuel.md): ratio to episode peak, causality, bootstrap sign."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_fuel as ff  # noqa: E402


def test_ratio_to_peak_uses_only_days_so_far_and_skips_missing():
    q = ff.ratio_to_peak([10, 20, np.nan, 8, 30, 12])
    assert np.isnan(q[0]) and q[1] == pytest.approx(1.0) and np.isnan(q[2])
    assert q[3] == pytest.approx(0.4) and q[4] == pytest.approx(1.0) and q[5] == pytest.approx(0.4)


def test_future_values_do_not_change_past_ratios():
    v = np.array([5.0, 9.0, 3.0, 7.0, 2.0, 11.0])
    full = ff.ratio_to_peak(v)
    for cut in range(1, len(v)):
        part = ff.ratio_to_peak(v[:cut])
        assert np.allclose(part, full[:cut], equal_nan=True)


def test_episodes_and_bootstrap_sign():
    assert ff.episodes([0, -1, -0.5, 1, 0]) == [(1, 2, -1), (3, 3, 1)]
    rng = np.random.default_rng(1)
    X = pd.DataFrame(dict(R=np.r_[rng.normal(-0.01, 0.01, 60), rng.normal(0.01, 0.01, 60)], flushed=np.r_[np.ones(60, bool), np.zeros(60, bool)],
                          week=np.tile(np.arange(20), 6)))
    d, p, ci = ff.boot_diff(X, "R", "flushed", "week", draws=300)
    assert d < 0 and p < 0.05 and ci[1] < 0
