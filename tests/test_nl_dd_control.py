"""Unit tests for tools/nl_dd_control.py (parity, exact daily VT rebalance cost, zero extra turnover on entry sizing)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nl_dd_control as ndc  # noqa: E402
import nl_quant_exits as nqe  # noqa: E402


def _make_df(rows, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(rows), freq="D", tz="UTC")
    return pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close"])


def test_build_scaled_book_parity_with_nl_quant_exits():
    idx = pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC")
    rng = np.random.default_rng(7)
    btc = _make_df([[100, 101, 99, 100]] * 20)
    pos = []
    for k in range(12):  # > 10 open -> tests gross cap parity too!
        c = np.exp(np.cumsum(rng.normal(-0.01, 0.06, 20))) * 10
        df = pd.DataFrame({"open": c, "high": c * 1.1, "low": c * 0.9, "close": c}, index=idx)
        p = nqe.simulate_position(df, btc, {}, {}, idx[k % 4], H=10, tp_drop=0.50)
        pos.append(p)
    net_ref, _ = nqe.build_book(pos, idx, coin_tp_cost=nqe.MAKER_TP)
    net_new, _ = ndc.build_scaled_book(pos, idx, coin_tp_cost=nqe.MAKER_TP)
    assert float((net_ref - net_new).abs().max()) < 1e-12


def test_daily_vt_charges_rebalance_cost_and_entry_sizing_has_no_extra_turnover():
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    coin = _make_df([[100, 100, 100, 100]] * 4)
    btc = _make_df([[100, 100, 100, 100]] * 4)
    p = nqe.simulate_position(coin, btc, {}, {}, idx[0], H=4, tp_drop=0.50)

    # Constant entry scale 0.5 -> only entry (0.05) + exit (0.05) = 0.10 trade total
    net_e, st_e = ndc.build_scaled_book([p], idx, entry_mults=[0.5])
    side = nqe.COIN_SIDE + nqe.HEDGE_SIDE
    assert abs(float(net_e.sum()) - (-0.10 * side)) < 1e-12

    # Daily scale [1.0, 0.5, 1.0, 0.5] -> entry 0.10 + |0.05-0.10| + |0.10-0.05| + |0.05-0.10| + exit 0.05 = 0.30 trade total!
    ds = pd.Series([1.0, 0.5, 1.0, 0.5], index=idx)
    net_d, st_d = ndc.build_scaled_book([p], idx, daily_scale=ds)
    assert abs(float(net_d.sum()) - (-0.30 * side)) < 1e-12
    assert st_d["ann_turnover"] > st_e["ann_turnover"] * 2.5


def test_pre_entry_sigma_is_strictly_causal():
    idx = pd.date_range("2024-01-01", periods=15, freq="D", tz="UTC")
    # First 10 days calm (+/-1%), day 10+ explodes 500% -> must NOT affect pre_entry_sigma at E=idx[10]!
    c1 = [100 * (1.01 ** i) for i in range(10)] + [500, 1000, 2000, 4000, 8000]
    c2 = [100 * (1.01 ** i) for i in range(10)] + [100, 100, 100, 100, 100]
    df1 = pd.DataFrame({"close": c1}, index=idx)
    df2 = pd.DataFrame({"close": c2}, index=idx)
    s1 = ndc.pre_entry_sigma(df1, idx[0], idx[10])
    s2 = ndc.pre_entry_sigma(df2, idx[0], idx[10])
    assert abs(s1 - s2) < 1e-12
