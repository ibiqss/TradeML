"""tools/research_core.py: statistics on synthetic data, cost profiles, and (snapshot-backed) sleeve reproduction of the 2026-10-18/19 numbers."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

needs_snap = pytest.mark.skipif(not (ROOT / "data/snapshots/refresh_20261014/historical/BTCUSDT_1h.parquet").exists(), reason="snapshot not present")


def test_sharpe_and_perf_on_known_series():
    idx = pd.date_range("2024-01-01", periods=400, freq="D", tz="UTC")
    x = pd.Series(np.where(np.arange(400) % 2 == 0, 0.02, -0.01), index=idx)
    m, s = x.mean(), x.std()
    assert abs(rc.sharpe(x) - m / s * math.sqrt(365)) < 1e-12
    p = rc.perf(pd.Series([0.1, -0.5, 0.2], index=idx[:3]))
    assert p["max_dd_pct"] == -50.0                        # 1.1 -> 0.55 -> 0.66: drawdown from 1.1 is -50 %
    assert p["worst_day_pct"] == -50.0
    assert abs(p["total_pct"] - ((1.1 * 0.5 * 1.2) - 1) * 100) < 0.01


def test_periods_split_on_boundaries():
    idx = pd.date_range("2022-01-01", "2026-12-31", freq="D", tz="UTC")
    x = pd.Series(0.001, index=idx)
    p = rc.periods(x)
    assert p["selection"]["days"] == (rc.SEL1 - rc.SEL0).days
    assert p["half1"]["days"] + p["half2"]["days"] == p["selection"]["days"]
    assert p["test"]["days"] == (rc.END - rc.SEL1).days


def test_tstat_clustered_equals_iid_when_one_obs_per_day_and_shrinks_with_duplicates():
    rng = np.random.default_rng(1)
    t = pd.date_range("2024-01-01", periods=300, freq="D", tz="UTC")
    v = rng.normal(0.01, 0.05, 300)
    iid = v.mean() / (v.std(ddof=0) / math.sqrt(300))
    assert abs(rc.tstat_clustered(v, t) - iid) < 1e-9
    # the same 300 values entered twice on the same days: clustering must not double the evidence
    t2, v2 = t.append(t), np.concatenate([v, v])
    assert abs(rc.tstat_clustered(v2, t2) - iid) < 1e-6


def test_holm_matches_definition():
    adj = rc.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12


def test_nw_ols_recovers_slope():
    rng = np.random.default_rng(2)
    x = rng.normal(size=2000)
    y = 0.5 + 2.0 * x + rng.normal(size=2000)
    b, t = rc.nw_ols(y, x[:, None], 5)
    assert abs(b[1] - 2.0) < 0.1 and t[1] > 30


def test_same_month_random_keeps_month_and_side():
    seen = []
    cands = {"BTC": {pd.Period("2025-03", "M"): np.array([10, 11, 12])}}
    def net(coin, i, side):
        seen.append((coin, i, side))
        return 0.0
    rc.same_month_random([dict(coin="BTC", t=pd.Timestamp("2025-03-15", tz="UTC"), side=-1.0)], net, cands, reps=20)
    assert all(c == "BTC" and i in (10, 11, 12) and sd == -1.0 for c, i, sd in seen)


def test_equal_risk_and_contribution_on_synthetic_sleeves():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2022-03-01", "2026-10-13", freq="D", tz="UTC")
    X = pd.DataFrame(dict(A=rng.normal(0.002, 0.02, len(idx)), B=rng.normal(0.001, 0.04, len(idx))), index=idx)
    w = rc.equal_risk(X, np.ones(len(idx), bool))
    assert abs(w["A"] / w["B"] - X["B"].std() / X["A"].std()) < 1e-9
    good = pd.Series(rng.normal(0.002, 0.02, len(idx)), index=idx)   # positive, uncorrelated -> must help every sleeve
    c = rc.contribution(good, X)
    for k, r in c["add"].items():
        assert r["with_candidate"][0] > r["base"][0], k


def test_use_costs_sets_engine_constants():
    import crowd_economics as ce
    import k2c4_core as core
    old = (ce.MAKER, ce.FALLBACK, core.COST)
    try:
        rc.use_costs("REAL_USDT")
        assert (ce.MAKER, ce.FALLBACK, core.COST) == (0.0002, 0.00055, 0.0011)
    finally:
        ce.MAKER, ce.FALLBACK, core.COST = old


@needs_snap
def test_sleeves_reproduce_the_reported_numbers():
    """CROWD-F1 selection Sharpe 1.85 / last 11 m 1.64 and K2C4 1.46 / 1.84 under REAL_USDT_BNB (analysis/reports/loss_postmortem_20261018,
    analysis/reports/real_cost_20261018). After the 2026-10-19 funding-accrual fix (floor) CROWD-F1 selection is 1.84."""
    X = rc.sleeves("REAL_USDT_BNB")
    p = rc.periods(X["CROWD_F1"])
    assert abs(p["selection"]["sharpe"] - 1.84) <= 0.005 and abs(p["test"]["sharpe"] - 1.64) <= 0.01
    k = rc.periods(X["K2C4"])
    assert abs(k["selection"]["sharpe"] - 1.46) <= 0.01 and abs(k["test"]["sharpe"] - 1.84) <= 0.01



def test_max_drawdown_counts_a_loss_on_the_first_day():
    assert rc.perf(pd.Series([-0.12, 0.04, 0.03]))["max_dd_pct"] == -12.0
    assert rc.perf(pd.Series([0.10, -0.10]))["max_dd_pct"] == -10.0
