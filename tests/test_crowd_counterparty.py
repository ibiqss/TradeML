import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_counterparty as c  # noqa: E402


def test_episodes():
    assert c.episodes([0, 1, 1, 0, -1, -1, 1, 0, 1]).tolist() == [-1, 0, 0, -1, 1, 1, 2, -1, 3]


def test_day_bootstrap_diff_hand_value_and_clustering():
    x = np.array([1.0, 1.0, 0.0, 0.0])
    m = np.array([True, True, False, False])
    d = np.array(["a", "b", "a", "b"])
    est, p = c.day_bootstrap_diff(x, m, d, 500, np.random.default_rng(1))
    assert est == 1.0 and p == 0.0


def test_permutation_p():
    rng = np.random.default_rng(1)
    assert c.permutation_p(np.full(50, 1.0) + rng.normal(0, 0.01, 50), rng.normal(0, 0.01, 50), 300, np.random.default_rng(2)) < 0.01
    x = rng.normal(0, 1, 200)
    assert c.permutation_p(x[:100], x[100:], 300, np.random.default_rng(3)) > 0.05


def test_rolling_fit_residual_ignores_unknown_targets_and_the_future():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (400, 2))
    y = 2 * X[:, 0] - X[:, 1] + rng.normal(0, 0.01, 400)
    fit, res = c.rolling_fit_residual(y, X, horizon=3, win=365, minp=100)
    assert np.isnan(fit[:102]).all() and np.isfinite(fit[200])
    assert abs(res[300]) < 0.05
    y2 = y.copy()
    y2[250:] = 99.0
    fit2, _ = c.rolling_fit_residual(y2, X, horizon=3, win=365, minp=100)
    assert np.allclose(fit[:253], fit2[:253], equal_nan=True)  # rows < 253 never train on targets from row 250 on


def test_period_labels_and_group_means():
    t = pd.DatetimeIndex(["2023-01-01", "2024-06-01", "2026-01-01", "2026-02-01"], tz="UTC")
    lab = c.period_labels(t, pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"))
    assert lab.tolist() == ["half1", "half2", "test", "test"]
    g = c.group_means([0.01, 0.02, 0.03, -0.01], [True, False, True, False], lab)
    assert g["test"] == dict(aligned_bps=300.0, against_bps=-100.0, n=2) and g["half1"]["against_bps"] is None


def test_tercile_means_equal_groups():
    t = c.tercile_means(np.arange(9.0), np.r_[np.zeros(3), np.ones(3), 2 * np.ones(3)] / 1e4)
    assert {k: v["n"] for k, v in t.items()} == dict(low=3, mid=3, high=3) and t["high"]["mean_bps"] == 2.0
