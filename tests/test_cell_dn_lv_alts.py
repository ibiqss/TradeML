import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cell_dn_lv_alts as a  # noqa: E402
import regime_cell_rules as rcr  # noqa: E402

DAYS = pd.date_range("2023-01-01", periods=60, freq="D", tz="UTC")


def frame(on_days, c=None):
    d = pd.DataFrame(dict(c=100.0 if c is None else c, sig=0.02, size=1.0, P_oi=0.5, funding=0.0, cell="UP/HIVOL"), index=DAYS)
    for i in on_days:
        d.iloc[i, d.columns.get_loc("cell")] = "DOWN/LOVOL"
        d.iloc[i, d.columns.get_loc("P_oi")] = 0.9
        d.iloc[i, d.columns.get_loc("funding")] = 1.0
    return d


def test_trades_are_short_non_overlapping_with_round_trip_cost():
    c = pd.Series(100.0, index=DAYS)
    c.iloc[13:] = 90.0
    t = a.trades(frame([10, 11, 20], c), rcr.cell_dn_lv, DAYS[0], DAYS[-1], hold=3, side_cost=0.0005)
    assert [q["i"] for q in t] == [10, 20]
    assert t[0]["side"] == -1.0 and abs(t[0]["gross"] - 0.10) < 1e-12 and abs(t[0]["net"] - 0.099) < 1e-12


def test_trades_respect_the_period_and_the_data_end():
    t = a.trades(frame([5, 58]), rcr.cell_dn_lv, DAYS[10], DAYS[-1], hold=3)
    assert t == []


def test_clustered_t_groups_same_week_trades():
    times = list(DAYS[[0, 0, 0, 14, 28]])
    t, n = a.clustered_t([0.01, 0.01, 0.01, -0.005, 0.02], times, days=7)
    assert n == 3 and np.isfinite(t)


def test_random_control_hand_value():
    closes = {"X": np.array([100.0, 100, 100, 100, 90, 90, 90, 90])}
    pools = {"X": {DAYS[0].tz_convert(None).to_period("M"): np.array([1])}}
    rows = [dict(coin="X", t=DAYS[0], side=-1.0)]
    m = a.random_control(rows, pools, closes, 5, np.random.default_rng(1), hold=3, side_cost=0.0005)
    assert np.allclose(m, 0.1 - 0.001)


def test_decide_requires_every_gate():
    good = dict(n=40, mean_net=0.01, p_cluster=0.05, p_random=0.05, period_means=dict(half1=0.01, half2=0.0, test=0.02), mean_stress=0.005)
    assert a.decide(**good)[0] == "DOGRULANDI"
    for k, v in (("n", 29), ("mean_net", -0.001), ("p_cluster", 0.2), ("p_random", 0.2), ("period_means", dict(half1=0.01, half2=-0.001, test=0.01)), ("period_means", dict(half1=0.01, half2=None, test=0.01)), ("mean_stress", -0.001)):
        assert a.decide(**dict(good, **{k: v}))[0] == "DOGRULANMADI"


def test_coin_frame_columns_feed_the_rule():
    idx = pd.date_range("2022-01-01", periods=24 * 500, freq="h", tz="UTC")
    rng = np.random.default_rng(2)
    f = pd.DataFrame(dict(close=100 * np.exp(rng.normal(0, 0.005, len(idx)).cumsum()), oi_72h_z=rng.normal(0, 1, len(idx)), funding_z=rng.normal(0, 1, len(idx))), index=idx)
    days = pd.date_range("2022-01-02", periods=480, freq="D", tz="UTC")
    d = a.coin_frame(f, days, pd.Series("DOWN/LOVOL", index=days))
    assert {"c", "sig", "size", "P_oi", "funding", "cell"} <= set(d.columns)
    s = rcr.cell_dn_lv(d)
    assert set(s.unique()) <= {0.0, -1.0} and (s == -1.0).any()
