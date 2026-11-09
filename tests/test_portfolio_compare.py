import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import portfolio_compare as p  # noqa: E402

DAYS = pd.date_range("2022-03-01", periods=900, freq="D", tz="UTC")
S2 = np.array([[0.04, 0.0], [0.0, 0.01]])


def test_cap_norm_sums_to_one_and_respects_the_cap():
    w = p.cap_norm([0.9, 0.05, 0.05], 0.6)
    assert abs(w.sum() - 1) < 1e-12 and w.max() <= 0.6 + 1e-12 and abs(w[0] - 0.6) < 1e-12
    with pytest.raises(ValueError):
        p.cap_norm([1, 1, 1], 0.2)


def test_equal_risk_hand_values():
    assert np.allclose(p.w_equal_risk(S2), [1 / 3, 2 / 3])


def test_min_variance_uncorrelated_hand_values():
    assert np.allclose(p.w_min_variance(S2, cap=1.0), [0.2, 0.8], atol=1e-4)


def test_min_variance_respects_the_cap():
    assert p.w_min_variance(S2, cap=0.6).max() <= 0.6 + 1e-9


def test_risk_budget_equalises_contributions():
    S = np.array([[0.04, 0.01, 0.0], [0.01, 0.02, 0.0], [0.0, 0.0, 0.01]])
    w = p.w_risk_budget(S, cap=1.0)
    rc = w * (S @ w)
    assert np.allclose(rc / rc.sum(), 1 / 3, atol=1e-5)


def test_shrink_cov_keeps_variances_and_halves_covariance():
    R = np.random.default_rng(1).normal(0, 1, (500, 2))
    R[:, 1] += R[:, 0]
    s, c = np.cov(R, rowvar=False), p.shrink_cov(R, 0.5)
    assert np.allclose(np.diag(c), np.diag(s)) and abs(c[0, 1] - s[0, 1] / 2) < 1e-12


def legs(seed=1):
    return pd.DataFrame(np.random.default_rng(seed).normal(0.001, 0.01, (len(DAYS), 2)), index=DAYS, columns=["A", "B"])


def test_walk_alloc_ignores_the_future_and_starts_after_training():
    x = legs()
    a = p.walk_alloc(x, p.w_equal_risk, 1.0)
    cut = pd.Timestamp("2023-09-01", tz="UTC")
    y = x.copy()
    y.loc[y.index >= cut] *= 50
    b = p.walk_alloc(y, p.w_equal_risk, 1.0)
    assert np.allclose(a[a.index < cut], b[b.index < cut])
    assert a.index[0] == p.START and np.allclose(a.sum(axis=1), 1.0)


def test_vol_scale_uses_only_past_days_and_never_adds_risk():
    x = legs()["A"]
    k = p.vol_scale(x)
    y = x.copy()
    y.iloc[500:] *= 20
    assert np.allclose(k.iloc[:501], p.vol_scale(y).iloc[:501])
    assert k.max() <= 1.0 and p.vol_scale(y).iloc[520:].min() < 1.0


def test_stress_halve_values():
    x = legs()["A"]
    x.iloc[600:] *= 10
    k = p.stress_halve(x)
    assert set(k.unique()) == {0.5, 1.0} and k.iloc[640] == 0.5


def test_score_halve():
    s = pd.Series([0, 2, 3, 5], index=DAYS[:4])
    assert p.score_halve(s).tolist() == [1.0, 1.0, 0.5, 0.5]


def test_worst_windows_do_not_overlap_and_find_the_crash():
    m = pd.Series(0.0, index=DAYS)
    m.iloc[100:105] = -0.1
    m.iloc[300:305] = -0.05
    w = p.worst_windows(m, days=5, n=2)
    assert w[0] == (DAYS[100], DAYS[104]) and w[1] == (DAYS[300], DAYS[304])


def test_exposure_stats_and_scenarios():
    pos = pd.DataFrame(dict(BTC=[0.5, -0.2], ETH=[0.3, 0.2], SOL=[0.2, 0.0]), index=DAYS[:2])
    s = p.exposure_stats(pos)
    assert s["max_gross"] == 1.0 and s["max_abs_net"] == 1.0 and s["max_single_coin"] == 0.5 and s["days_all_same_side"] == 0.5
    r = p.scenario_losses(pos, shocks=(-0.2,))
    assert r["-20%"]["worst_pct"] == -20.0


def test_decide_needs_every_condition():
    good = dict(p=0.05, gain_pre=0.1, gain_test=0.1, gain_cost2=0.1)
    assert p.decide(dict(A=dict(good)))["A"]["beats_m0"]
    for k, v in (("p", 0.5), ("gain_pre", -0.1), ("gain_test", -0.1), ("gain_cost2", 0.0)):
        assert not p.decide(dict(A=dict(good, **{k: v})))["A"]["beats_m0"]
