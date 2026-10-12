"""Causality guards for research feature builders (2026-10-12 review): appending future data must not change past values."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import combo_context_study as cc  # noqa: E402
import levels_wf  # noqa: E402
import liq_map_wf  # noqa: E402


def _path(n, seed=7):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    high, low = close * (1 + rng.uniform(0, 0.01, n)), close * (1 - rng.uniform(0, 0.01, n))
    volume = rng.uniform(100, 200, n)
    buy = volume * rng.uniform(0.3, 0.7, n)
    oi = 1e4 + np.cumsum(rng.normal(0, 50, n))
    return high, low, close, volume, buy, oi


def test_liquidation_map_prefix_invariant_under_future_crash():
    high, low, close, volume, buy, oi = _path(400)
    prefix = liq_map_wf.build_map(high[:300], low[:300], close[:300], volume[:300], buy[:300], oi[:300])
    future_low = low.copy()
    future_low[350] = low[350] * 0.2  # a far lower future price must not shift earlier bins
    full = liq_map_wf.build_map(high, future_low, close, volume, buy, oi)
    for key, values in prefix.items():
        np.testing.assert_allclose(full[key][:300], values, equal_nan=True, err_msg=key)


def test_value_area_prefix_invariant_under_future_crash():
    high, low, close, volume, *_ = _path(24 * 12)
    cut = 24 * 9
    prefix = levels_wf.value_area(high[:cut], low[:cut], volume[:cut], 7)
    future_low = low.copy()
    future_low[-5] = low[-5] * 0.1
    full = levels_wf.value_area(high, future_low, volume, 7)
    for a, b in zip(prefix, full):
        np.testing.assert_allclose(b[:cut], a, equal_nan=True)


def test_known_does_not_carry_stale_values():
    grid = pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC")
    obs = pd.Series([1.0, 2.0], index=grid[[0, 2]])
    got = cc.known(obs, grid)
    assert got.iloc[2] == 2.0 and got.iloc[4] == 2.0  # 2h old: still valid
    assert got.iloc[5:].isna().all()  # older than MAX_AGE: missing, not carried forward
    assert cc.known(obs, grid, max_age=pd.Timedelta(days=1)).iloc[11] == 2.0


def test_k2c4_decisions_need_no_future_bars():
    import k2c4_core

    rng = np.random.default_rng(3)
    n = 600
    index = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    a = dict(close=close, open=close, high=close * 1.004, low=close * 0.996, fund_hourly=np.zeros(n),
             p4h=pd.Series(close * 1.004).rolling(4).max().shift(1).to_numpy(), p4l=pd.Series(close * 0.996).rolling(4).min().shift(1).to_numpy(),
             low24=pd.Series(close * 0.996).rolling(24).min().to_numpy(), high24=pd.Series(close * 1.004).rolling(24).max().to_numpy())
    for key in ("tsmom", "ret_72h_z", "oi_72h_z", "funding_z", "taker_buy_4h", "cb_premium_z", "r72_z", "pcvd72_z", "oi72_z"):
        a[key] = rng.normal(0, 1.2, n)
    a["tsmom"] = np.sign(a["tsmom"])
    a["taker_buy_4h"] = 0.5 + 0.1 * a["taker_buy_4h"]
    full = {(d["playbook"], d["j"], d["side"]) for d in k2c4_core.decisions(a, index, "BTC")}
    cut = 400
    prefix = {(d["playbook"], d["j"], d["side"]) for d in k2c4_core.decisions({k: v[:cut] for k, v in a.items()}, index[:cut], "BTC")}
    assert prefix == {x for x in full if x[1] < cut}
    # a C4 LONG whose trigger is the newest closed bar is decided at once, without any later bar
    b = {k: v[:cut].copy() for k, v in a.items()}
    j = cut - 1
    b["tsmom"][j - 4:] = 1.0
    b["r72_z"][j - 3], b["pcvd72_z"][j - 3], b["oi72_z"][j - 3] = -2.0, -1.0, 1.0
    b["close"][j] = b["p4h"][j] * 1.01
    assert ("C4", j, 1.0) in {(d["playbook"], d["j"], d["side"]) for d in k2c4_core.decisions(b, index[:cut], "BTC")}
    trades, _ = k2c4_core.execute([(d, {k: v[:cut] for k, v in a.items()}) for d in k2c4_core.decisions({k: v[:cut] for k, v in a.items()}, index[:cut], "BTC")],
                                  hold={"K2": 168, "C4": 72})
    assert all(t["status"] in ("TIME", "STOP", "PENDING") for t in trades)
