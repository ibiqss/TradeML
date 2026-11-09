"""Hand-computed and leak checks of tools/crowd_mechanism.py (2026-11-09)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_mechanism as cm  # noqa: E402

IDX = pd.date_range("2023-01-01", periods=500, freq="D", tz="UTC")


def test_trailing_active_uses_only_earlier_days():
    rng = np.random.default_rng(1)
    mag = pd.Series(rng.random(500), index=IDX)
    share = pd.Series(0.5, index=IDX)
    a = cm.trailing_active(mag, share)
    assert not a.iloc[: cm.MIN_TRAIN].any()
    i = 300
    assert a.iloc[i] == (mag.iloc[i] >= np.quantile(mag.iloc[max(0, i - cm.TRAIN):i], 0.5))
    m2 = mag.copy()
    m2.iloc[400:] = 99.0
    assert (cm.trailing_active(m2, share).iloc[:400] == a.iloc[:400]).all()


def test_trailing_share_is_lagged():
    active = pd.Series(np.r_[np.ones(300), np.zeros(200)].astype(bool), index=IDX)
    s = cm.trailing_share(active)
    assert s.iloc[0] == 0.5 and s.iloc[300] == 1.0 and s.iloc[301] < 1.0


def test_shuffle_keeps_counts_inside_cells():
    side = np.array([1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    cell = np.array([0, 0, 0, 1, 1, 1])
    new = cm.shuffle_sides(side, cell, np.random.default_rng(3))
    assert sorted(new[:3]) == sorted(side[:3]) and sorted(new[3:]) == sorted(side[3:])


def test_walk_forward_skips_targets_unknown_at_refit_and_predicts_a_known_line():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(dict(a=rng.normal(size=500)), index=IDX)
    y = 2.0 * X["a"] + 1.0
    p = cm.walk_forward(X, y, 3)
    m = p.notna()
    assert m.any() and np.allclose(p[m], y[m])
    assert not m.iloc[:365].any()                             # fewer than min_days training rows
    y2 = y.copy()
    y2.iloc[420:] = 1e6                                       # later outcomes cannot change earlier predictions
    y2 = y2.where(y2.index >= IDX[420], y)
    q = cm.walk_forward(X, y2, 3)
    cutoff = pd.Timestamp("2024-02-01", tz="UTC")            # IDX[420] is 2024-02-25: predictions made at or before the 2024-02 refit use only earlier targets
    assert np.allclose(q[q.index < pd.Timestamp("2024-03-01", tz="UTC")].dropna(), p[p.index < pd.Timestamp("2024-03-01", tz="UTC")].dropna()) and cutoff < IDX[420]


def test_oos_r2_formula():
    y, p = np.array([1.0, -1.0, 2.0]), np.array([1.0, -1.0, 0.0])
    assert cm.oos_r2(y, p) == pytest.approx(1 - 4.0 / 6.0)
    assert cm.oos_r2(y, np.zeros(3)) == pytest.approx(0.0)


def test_mechanical_share_is_zero_when_the_window_does_not_move_the_z():
    g = pd.date_range("2023-01-01", periods=4000, freq="h", tz="UTC")
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(1.5, 0.2, 4000), index=g)
    s = cm.z_mechanical_share(r, g[g.hour == 0][120:], 24)
    assert 0.0 <= s < 0.05                                    # a day of 90 moves the mean and std very little


def test_fitted_signal_is_causal():
    rng = np.random.default_rng(5)
    X = pd.DataFrame(dict(a=rng.normal(size=500)), index=IDX)
    z = 0.5 * X["a"] + pd.Series(rng.normal(0, 0.01, 500), index=IDX)
    f = cm.fitted_signal(z, X)
    assert f.iloc[: cm.MIN_TRAIN].isna().all() and f.iloc[300] == pytest.approx(0.5 * X["a"].iloc[300], abs=0.01)
    z2 = z.copy()
    z2.iloc[400:] += 50.0
    a, b = f.iloc[:400].to_numpy(), cm.fitted_signal(z2, X).iloc[:400].to_numpy()
    assert np.allclose(a[np.isfinite(a)], b[np.isfinite(b)])
