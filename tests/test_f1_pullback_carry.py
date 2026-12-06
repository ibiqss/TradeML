import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import f1_climax_exits as ce  # noqa: E402
import f1_pullback_carry as pc  # noqa: E402


def _synth(n_days=80, moves=None, fund_map=None):
    grid = pd.date_range("2025-01-01", periods=n_days * 24 + 1, freq="1h", tz="UTC")
    days = pd.date_range("2025-01-01", periods=n_days, freq="1D", tz="UTC")
    px = np.full(len(grid), 100.0)
    rng = np.random.default_rng(11)
    cur = 100.0
    for d in range(1, n_days):
        mv = moves.get(d, float(rng.normal(0.0, 0.02))) if moves else float(rng.normal(0.0, 0.02))
        nxt = cur * (1.0 + mv)
        px[(d - 1) * 24 + 1 : d * 24 + 1] = np.linspace(cur, nxt, 24)
        cur = nxt
    ohlc = pd.DataFrame({"high": px * 1.002, "low": px * 0.998, "close": px}, index=grid)
    fund = pd.Series(0.0, index=grid)
    if fund_map:
        for d, f_day in fund_map.items():
            # Place funding strictly inside (d-1 .. d] (last hour before d0)
            fund.iloc[d * 24] = f_day
    w = pd.Series(-1.0, index=days)  # SHORT
    return ohlc, fund, w


def test_parity_none_matches_climax():
    ohlc, fund, w = _synth(75)
    s1, _ = pc.simulate_coin_pc(ohlc, fund, w, None)
    s2, _ = ce.simulate_coin_climax(ohlc, fund, w, None)
    assert float((s1 - s2).abs().max()) == 0.0


def test_strict_causality_ohlc_and_funding():
    ohlc, fund, w = _synth(80, moves={55: 0.08}, fund_map={56: 0.001})
    cut = w.index[60]
    ohlc2 = ohlc.copy()
    ohlc2.loc[ohlc2.index > cut, ["high", "low", "close"]] *= 3.0
    fund2 = fund.copy()
    fund2.loc[fund2.index > cut] = -0.05
    for _, _, rule in pc.RULES:
        w1, _ = pc.compute_modifiers(ohlc, fund, w, rule)
        w2, _ = pc.compute_modifiers(ohlc2, fund2, w, rule)
        assert float((w1.loc[:cut] - w2.loc[:cut]).abs().max()) == 0.0
        r1, _ = pc.simulate_coin_pc(ohlc, fund, w, rule)
        r2, _ = pc.simulate_coin_pc(ohlc2, fund2, w, rule)
        assert float((r1.loc[: w.index[59]] - r2.loc[: w.index[59]]).abs().max()) == 0.0


def test_pullback_and_carry_triggers():
    # SHORT position: +6% jump on day 55 is adverse (st1 < -1.0) -> PULLBACK_15X gives -1.50
    # Positive funding +0.0008 (+8 bps) on day 56 pays shorts -> CARRY_TILT gives -1.35
    # Negative funding -0.0005 (-5 bps) on day 57 hurts shorts -> CARRY_TILT gives -0.65, CARRY_DEFEND gives -0.50
    ohlc, fund, w = _synth(80, moves={55: 0.06}, fund_map={56: 0.0008, 57: -0.0005})
    wpb, st_pb = pc.compute_modifiers(ohlc, fund, w, dict(pb_k=1, pb_thr=-1.0, pb_mult=1.50, carry=None, volcap=False))
    assert st_pb["pb_days"] >= 1 and np.isclose(wpb.iloc[55], -1.50)

    wct, st_ct = pc.compute_modifiers(ohlc, fund, w, dict(pb_k=None, carry=dict(hi=5.0, hi_m=1.35, lo=-3.0, lo_m=0.65), volcap=False))
    assert st_ct["carry_up"] >= 1 and st_ct["carry_dn"] >= 1
    assert np.isclose(wct.iloc[56], -1.35) and np.isclose(wct.iloc[57], -0.65)

    wcd, _ = pc.compute_modifiers(ohlc, fund, w, dict(pb_k=None, carry=dict(hi=999.0, hi_m=1.0, lo=-3.0, lo_m=0.50), volcap=False))
    assert np.isclose(wcd.iloc[57], -0.50)
