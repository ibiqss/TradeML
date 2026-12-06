import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import f1_climax_exits as ce  # noqa: E402
import f1_quant_harvest as qh  # noqa: E402


def _synthetic_ohlc(n_days=90, daily_moves=None, wick_day=None):
    grid = pd.date_range("2025-01-01", periods=n_days * 24 + 1, freq="1h", tz="UTC")
    days = pd.date_range("2025-01-01", periods=n_days, freq="1D", tz="UTC")
    px = np.full(len(grid), 100.0)
    rng = np.random.default_rng(7)
    cur = 100.0
    for d in range(1, n_days):
        mv = daily_moves.get(d, float(rng.normal(0.0, 0.02))) if daily_moves else float(rng.normal(0.0, 0.02))
        nxt = cur * (1.0 + mv)
        i0 = (d - 1) * 24
        i1 = d * 24
        px[i0 + 1 : i1 + 1] = np.linspace(cur, nxt, 24)
        cur = nxt
    high = px * 1.003
    low = px * 0.997
    if wick_day is not None:
        d, mult = wick_day
        high[d * 24 + 6] = px[d * 24] * mult
    ohlc = pd.DataFrame({"high": high, "low": low, "close": px}, index=grid)
    fund = pd.Series(0.0, index=grid)
    w = pd.Series(1.0, index=days)
    return ohlc, fund, w


def test_parity_none_matches_climax_engine():
    ohlc, fund, w = _synthetic_ohlc(n_days=75)
    s1, _ = qh.simulate_coin_harvest(ohlc, fund, w, None)
    s2, _ = ce.simulate_coin_climax(ohlc, fund, w, None)
    assert float((s1 - s2).abs().max()) == 0.0


def test_strict_causality_no_future_leak():
    ohlc, fund, w = _synthetic_ohlc(n_days=80, daily_moves={55: 0.12, 65: -0.15})
    ohlc_mut = ohlc.copy()
    cut_day = w.index[60]
    future_mask = ohlc_mut.index > cut_day
    ohlc_mut.loc[future_mask, ["high", "low", "close"]] *= 2.5

    for _, _, rule in qh.RULES:
        w1, _ = qh.compute_causal_modifiers(ohlc, w, rule)
        w2, _ = qh.compute_causal_modifiers(ohlc_mut, w, rule)
        assert float((w1.loc[:cut_day] - w2.loc[:cut_day]).abs().max()) == 0.0

        r1, _ = qh.simulate_coin_harvest(ohlc, fund, w, rule)
        r2, _ = qh.simulate_coin_harvest(ohlc_mut, fund, w, rule)
        # Returns up to cut_day - 1 use bars strictly <= cut_day
        prev_day = w.index[59]
        assert float((r1.loc[:prev_day] - r2.loc[:prev_day]).abs().max()) == 0.0


def test_climax_close_and_volcap_trigger_expected_weights():
    # Day 55 jumps +12% (> 2.5 sigma) and closes at top -> day 55 00:00 UTC (index 55) sees prev 24h jump
    ohlc, fund, w = _synthetic_ohlc(n_days=80, daily_moves={55: 0.14})
    w_half, st_h = qh.compute_causal_modifiers(ohlc, w, dict(climax_mult=0.5, vol_win=None))
    w_flat, st_f = qh.compute_causal_modifiers(ohlc, w, dict(climax_mult=0.0, vol_win=None))
    assert st_h["climax_days"] >= 1
    assert st_f["climax_days"] >= 1
    assert np.isclose(w_half.iloc[55], 0.5)
    assert np.isclose(w_flat.iloc[55], 0.0)

    # Vol spike after big moves triggers VOLCAP_10D < 1.0 but stays >= 0.35
    w_vc, st_vc = qh.compute_causal_modifiers(ohlc, w, dict(climax_mult=None, vol_win=10, vol_thr=1.50, vol_floor=0.35))
    assert st_vc["volcap_days"] >= 1
    assert 0.35 <= w_vc.iloc[56] < 1.0
