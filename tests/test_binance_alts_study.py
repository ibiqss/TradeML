"""Unit tests for tools/binance_alts_study.py (causality, funding sign, turnover, delist penalty)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import binance_alts_study as bas  # noqa: E402


def test_xs_momentum_causality_and_accounting():
    days = pd.date_range("2024-01-01", "2024-04-30", freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    cols = [f"C{i}" for i in range(12)]
    # Synthetic trending prices
    rets = pd.DataFrame(rng.normal(0.0, 0.02, (len(days), len(cols))), index=days, columns=cols)
    close = 100.0 * (1.0 + rets).cumprod()
    qvol = pd.DataFrame(50_000_000.0, index=days, columns=cols)
    elig = bas.eligible_mask(close, qvol, min_vol=10_000_000.0, min_days=30)

    w1 = bas.build_xs_momentum_weights(close, elig, mode="7D", k=2, rebal_weekday=6)
    # Mutate all future prices after 2024-03-10 -> weights on or before 2024-03-10 MUST NOT change
    cut = pd.Timestamp("2024-03-10", tz="UTC")
    close_mut = close.copy()
    close_mut.loc[close_mut.index > cut] = 999999.0
    elig_mut = bas.eligible_mask(close_mut, qvol, min_vol=10_000_000.0, min_days=30)
    w2 = bas.build_xs_momentum_weights(close_mut, elig_mut, mode="7D", k=2, rebal_weekday=6)
    assert np.allclose(w1.loc[:cut].to_numpy(), w2.loc[:cut].to_numpy())
    # Dollar neutral on every active day
    assert np.allclose(w1.sum(axis=1).to_numpy(), 0.0)


def test_simulate_funding_sign_and_delist():
    days = pd.date_range("2024-05-01", "2024-05-05", freq="D", tz="UTC")
    close = pd.DataFrame({"A": [100.0, 110.0, np.nan, np.nan, np.nan], "B": [100.0, 100.0, 100.0, 100.0, 100.0]}, index=days)
    # Positive funding: long pays (-), short receives (+)
    fund = pd.DataFrame({"A": [0.0, 0.001, 0.0, 0.0, 0.0], "B": [0.0, 0.001, 0.0, 0.0, 0.0]}, index=days)
    w = pd.DataFrame({"A": [0.5, 0.5, 0.0, 0.0, 0.0], "B": [-0.5, -0.5, 0.0, 0.0, 0.0]}, index=days)
    net, px, fu, co, turn = bas.simulate_xs_weights(close, fund, w, taker_side=0.0005, delist_penalty=0.01)
    # Day 2 (2024-05-02): A +10% * 0.5 = +0.05, B 0; funding nets to 0 (+0.5*0.001 paid, -0.5*0.001 received); initial turn 1.0 * 0.0005 = 0.0005
    assert abs(px.iloc[1] - 0.05) < 1e-12
    assert abs(fu.iloc[1] - 0.0) < 1e-12
    assert abs(co.iloc[1] - 0.0005) < 1e-12
    # Day 3 (2024-05-03): A disappeared while held 0.5 -> delist penalty 0.5 * 0.01 = -0.005
    assert abs(px.iloc[2] - (-0.005)) < 1e-12
