import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import indep_legs as il  # noqa: E402

DAYS = pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC")


def test_base_map_prefers_plain_ticker_and_reads_multiplier():
    m = il.base_map(["1000PEPE", "PEPE", "1000000MOG", "SOL"])
    assert m["PEPE"] == ("PEPE", 1.0) and m["MOG"] == ("1000000MOG", 1e6) and m["SOL"] == ("SOL", 1.0)


def test_relative_premium_handles_multiplier_and_drops_bad_mapping():
    btc = pd.Series(50000.0, index=DAYS)
    b = pd.DataFrame({"1000BONK": 0.02, "XYZ": 1.0}, index=DAYS)  # BONK coin = 0.00002
    v = pd.DataFrame({"BTC": 50000.0 * 1300, "BONK": 0.00002 * 1300 * 1.05, "XYZ": 1300 * 3.0}, index=DAYS)  # XYZ = ticker collision
    rp = il.relative_premium(v, b, btc, il.base_map(b.columns))
    assert list(rp.columns) == ["1000BONK"]
    assert np.allclose(rp["1000BONK"], np.log(1.05))


def test_premium_score_direction_and_own_z():
    x = pd.Series(np.r_[np.zeros(100), np.full(20, 0.1)] + np.random.default_rng(0).normal(0, 0.01, 120), index=DAYS)
    rp = pd.DataFrame({"A": x})
    fade = il.premium_score(rp, 1, -1.0)["A"]
    assert fade.iloc[100] < -2  # premium jump -> strongly negative score under FADE
    assert fade.iloc[:59].isna().all()


def test_cost_buckets_and_simulate_lag():
    q = pd.DataFrame({"A": np.full(120, 5e6), "B": np.full(120, 2e8)}, index=DAYS)
    c = il.cost_side(q)
    assert c["A"].iloc[-1] == 11.3e-4 and c["B"].iloc[-1] == 6.7e-4
    close = pd.DataFrame({"A": np.linspace(100, 220, 120), "B": 100.0}, index=DAYS)
    W = pd.DataFrame(0.0, index=DAYS, columns=["A", "B"])
    W.iloc[10:, 0] = 0.5
    s = il.simulate(close, pd.DataFrame(0.0, index=DAYS, columns=["A", "B"]), W, c)
    r = close["A"].pct_change()
    assert s["net"].iloc[10] == 0.0  # weight set at d=10 earns from d=11
    assert abs(s["net"].iloc[11] - (0.5 * r.iloc[11] - 0.5 * 11.3e-4)) < 1e-12
    assert abs(s["net"].iloc[12] - 0.5 * r.iloc[12]) < 1e-12


def test_growth_is_log_ratio_of_30_day_sums():
    x = pd.DataFrame({"A": np.r_[np.ones(60), 2 * np.ones(60)]}, index=DAYS)
    g = il.growth(x)["A"]
    assert abs(g.iloc[89] - np.log(2)) < 1e-12 and abs(g.iloc[59]) < 1e-12
