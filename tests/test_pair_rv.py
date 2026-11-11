import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pair_rv as p  # noqa: E402


def zf(z):
    return pd.DataFrame(dict(z=np.asarray(z, float)))


def test_revert_enters_against_the_stretch_and_exits_on_the_zero_cross():
    tr = p.revert_trades(zf([0, 2.5, 1.5, 0.5, -0.2, 0, 0]), max_hold=10)
    assert tr == [(1, 4, -1.0)]
    tr2 = p.revert_trades(zf([0, -2.1, -1, 0.3, 0]), max_hold=10)
    assert tr2 == [(1, 3, 1.0)]


def test_revert_time_exit_and_no_overlap():
    z = [2.2] + [1.0] * 12 + [2.5, 3.0, 1, -1, 0]
    tr = p.revert_trades(zf(z), max_hold=10)
    assert tr[0] == (0, 10, -1.0) and tr[1][0] == 13


def test_revert_drops_a_trade_without_an_exit_in_the_data():
    assert p.revert_trades(zf([0, 0, 2.5, 1.0]), max_hold=10) == []


def test_trend_trades_fixed_hold():
    tr = p.trend_trades(pd.DataFrame(dict(trend=[0, 1.2, 1.2, 1.2, 0, 0, 0, 0, 0, 0, -1.5, 0, 0, 0, 0, 0, 0, 0, 0])), hold=7)
    assert tr == [(1, 8, 1.0), (10, 17, -1.0)]


def test_trade_net_cost_and_sign():
    lr = np.array([0.0, 0.0, 0.05])
    assert abs(p.trade_net(lr, 0, 2, 1.0, 0.0005) - (0.05 - 0.002)) < 1e-12
    assert abs(p.trade_net(lr, 0, 2, -1.0, 0.0005) - (-0.05 - 0.002)) < 1e-12


def test_ratio_features_known_at_the_close():
    idx = pd.date_range("2023-01-01", periods=100, freq="D", tz="UTC")
    rng = np.random.default_rng(1)
    a = pd.Series(100 * np.exp(rng.normal(0, 0.02, 100).cumsum()), index=idx)
    b_ = pd.Series(100 * np.exp(rng.normal(0, 0.02, 100).cumsum()), index=idx)
    f = p.ratio_features(a, b_)
    a2 = a.copy()
    a2.iloc[60:] *= 3
    g = p.ratio_features(a2, b_)
    assert np.allclose(f.iloc[:60].fillna(-9), g.iloc[:60].fillna(-9))
    assert f["z"].iloc[:29].isna().all() and np.isfinite(f["z"].iloc[40])
    assert abs(f["lr"].iloc[50] - math.log(a.iloc[50] / b_.iloc[50])) < 1e-12


def test_daily_weights_hold_until_the_day_before_exit():
    w = p.daily_weights(8, [(1, 4, -1.0)], np.full(8, 2.0), 0.5)
    assert w.tolist() == [0, -1, -1, -1, 0, 0, 0, 0]


GOOD = dict(n=40, mean_net=0.01, p=0.05, q=0.1, p_random=0.05, period_means=dict(half1=0.0, half2=0.01, test=0.01), mean_stress=0.002, group_means=dict(CORE=0.01, ALTS=0.0))


def test_decide():
    assert p.decide(**GOOD)[0] == "PAPER-IZLEME"


@pytest.mark.parametrize("k,v", [("n", 29), ("p", 0.2), ("q", 0.3), ("p_random", 0.2), ("mean_stress", 0.0), ("group_means", dict(CORE=-0.001, ALTS=0.01)), ("period_means", dict(half1=0.01, half2=None, test=0.01))])
def test_decide_rejects(k, v):
    assert p.decide(**dict(GOOD, **{k: v}))[0] == "RED"
