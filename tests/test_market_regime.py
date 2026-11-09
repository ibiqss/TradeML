import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import market_regime as r  # noqa: E402

DAYS = pd.date_range("2022-01-01", periods=800, freq="D", tz="UTC")


def random_inputs(seed=1):
    rng = np.random.default_rng(seed)
    rets = pd.DataFrame(rng.normal(0, 0.03, (800, 3)), index=DAYS, columns=["BTC", "ETH", "SOL"])
    c = 100 * (1 + rets["BTC"]).cumprod()
    return c, pd.Series(rng.uniform(-1, 1, 800), index=DAYS), rets, pd.Series(rng.uniform(1e9, 5e9, 800), index=DAYS), pd.Series(rng.uniform(30, 100, 800), index=DAYS)


def test_efficiency_ratio_hand_values():
    up = pd.Series(np.arange(100.0))
    assert abs(r.efficiency_ratio(up, 30).iloc[50] - 1.0) < 1e-12
    zig = pd.Series(np.tile([0.0, 1.0], 50))
    assert r.efficiency_ratio(zig, 30).iloc[50] == 0.0


def test_mean_pair_corr_perfect_and_opposite():
    x = pd.Series(np.random.default_rng(1).normal(0, 1, 100))
    d = pd.DataFrame(dict(A=x, B=2 * x, C=-x))
    assert abs(r.mean_pair_corr(d, 30).iloc[50] - (1 - 1 - 1) / 3) < 1e-9


def test_amihud_rises_when_volume_falls():
    ret = pd.Series(0.02, index=range(60))
    assert r.amihud(ret, pd.Series(1e6, index=range(60))).iloc[-1] > r.amihud(ret, pd.Series(1e9, index=range(60))).iloc[-1]


def test_drawdown_hand_value():
    c = pd.Series([100.0] * 40 + [80.0])
    assert abs(r.drawdown(c, 90).iloc[-1] + 0.2) < 1e-12


def test_stress_count_counts_recent_shocks():
    rng = np.random.default_rng(2)
    x = pd.Series(rng.normal(0, 0.01, 100))
    x.iloc[95] = 0.2
    assert r.stress_count(x, 7).iloc[97] >= 1
    assert r.stress_count(x, 7).iloc[:20].isna().all()


def test_labels():
    p = pd.Series([0.1, 0.5, 0.9, np.nan])
    assert r.bucket(p).tolist() == ["LOW", "MID", "HIGH", "NA"]
    assert r.trend_label(pd.Series([0.5, -0.75, 0.25, np.nan])).tolist() == ["UP", "DOWN", "RANGE", "NA"]


def test_dimensions_ignore_the_future():
    c, t, rets, q, iv = random_inputs()
    a = r.dimensions(c, t, rets, q, iv)
    cut = 600
    rets2, c2, q2, iv2, t2 = rets.copy(), c.copy(), q.copy(), iv.copy(), t.copy()
    rets2.iloc[cut:] *= 25
    c2.iloc[cut:] *= 9
    q2.iloc[cut:] *= 0.01
    iv2.iloc[cut:] *= 7
    t2.iloc[cut:] = 1.0
    b_ = r.dimensions(c2, t2, rets2, q2, iv2)
    assert a.iloc[:cut].equals(b_.iloc[:cut])
    assert {"TREND_DIR", "TREND_STRENGTH", "RV", "VOL_CHANGE", "CORR", "ILLIQUIDITY", "DRAWDOWN", "STRESS_7D", "IV", "IV_MINUS_RV", "STRESS_SCORE"} <= set(a.columns)


def test_dimensions_work_without_iv():
    c, t, rets, q, _ = random_inputs()
    a = r.dimensions(c, t, rets, q)
    assert "IV" not in a and a["STRESS_SCORE"].between(0, 5).all()


def test_regime_table():
    x = pd.Series([0.01, 0.01, -0.02, 0.0], index=DAYS[:4])
    lab = pd.Series(["LOW", "LOW", "HIGH", "NA"], index=DAYS[:4])
    t = r.regime_table(x, lab, [DAYS[0], DAYS[2], DAYS[2]])
    assert t["LOW"]["days"] == 2 and t["LOW"]["sum_pct"] == 2.0 and t["LOW"]["trades"] == 1 and t["HIGH"]["trades"] == 2 and "NA" not in t


def test_instrument_parsing():
    assert r.expiry_of("BTC-29APR22-42000-C") == pd.Timestamp("2022-04-29 08:00", tz="UTC")
    assert r.expiry_of("BTC-1JAN25-42000-P") == pd.Timestamp("2025-01-01 08:00", tz="UTC")
    assert r.strike_of("BTC-29APR22-42000-C") == 42000.0


def test_atm_iv_filters_strike_and_expiry():
    t = pd.Timestamp("2022-04-11", tz="UTC")
    d = pd.DataFrame(dict(instrument_name=["BTC-29APR22-40000-C", "BTC-29APR22-70000-C", "BTC-12APR22-40000-C", "BTC-29APR22-41000-P"], iv=[60.0, 200.0, 300.0, 70.0], index_price=[40000.0] * 4))
    assert r.atm_iv(d, t) == 65.0
