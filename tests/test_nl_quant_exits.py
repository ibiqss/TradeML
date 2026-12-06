"""Unit tests for tools/nl_quant_exits.py (parity, stop-first tie-break, partial TP, small-capital hedge)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import new_listing_study as nls  # noqa: E402
import nl_quant_exits as nqe  # noqa: E402


def _make_df(rows, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(rows), freq="D", tz="UTC")
    return pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close"])


def test_parity_with_new_listing_study():
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC")
    btc_c = np.exp(np.cumsum(rng.normal(0.0, 0.02, 60))) * 50_000
    btc = pd.DataFrame({"open": btc_c, "high": btc_c * 1.02, "low": btc_c * 0.98, "close": btc_c}, index=idx)
    fb = pd.Series(0.0001, index=idx)
    pos_old, pos_new = [], []
    for k in range(5):
        c = np.exp(np.cumsum(rng.normal(-0.01, 0.09, 60))) * 10.0
        df = pd.DataFrame({"open": c, "high": c * 1.15, "low": c * 0.85, "close": c}, index=idx)
        fc = pd.Series(-0.0002, index=idx)
        E = idx[k * 4]
        p_old = nls.position(df, btc, fc, fb, E, 28)
        p_new = nqe.simulate_position(df, btc, fc, fb, E, 28, tp_drop=None)
        assert p_old["how"] == p_new["how"]
        assert float((p_old["pnl"] - p_new["pnl"]).abs().max()) < 1e-12
        pos_old.append(p_old)
        pos_new.append(p_new)
    net_old, n_old = nls.book(pos_old, idx)
    net_new, n_new = nqe.build_book(pos_new, idx, coin_tp_cost=nqe.MAKER_TP)
    assert (n_old == n_new).all()
    assert float((net_old - net_new).abs().max()) < 1e-12


def test_stop_first_tie_break_and_full_tp():
    # Entry 100 -> stop=150, tp40=60. Day 0 hits both hi=160 and lo=55 -> STOP must win!
    coin_both = _make_df([[100, 160, 55, 70], [70, 72, 68, 70]])
    btc = _make_df([[100, 101, 99, 100], [100, 101, 99, 100]])
    p_both = nqe.simulate_position(coin_both, btc, {}, {}, coin_both.index[0], H=5, tp_drop=0.40, tp_frac=1.0)
    assert p_both["how"] == "stop" and p_both["tp_day"] is None and len(p_both["pnl"]) == 1
    assert abs(float(p_both["pnl"].iloc[0]) - (-0.50)) < 1e-12

    # Clean TP fill on day 1 (lo=58 <= 60): exits at 60 (+40% coin short profit vs day-0 close 90 -> -(60/90 - 1))
    coin_tp = _make_df([[100, 105, 88, 90], [90, 92, 58, 75], [75, 80, 70, 78]])
    btc3 = _make_df([[100, 101, 99, 100], [100, 101, 99, 100], [100, 101, 99, 100]])
    p_tp = nqe.simulate_position(coin_tp, btc3, {}, {}, coin_tp.index[0], H=5, tp_drop=0.40, tp_frac=1.0)
    assert p_tp["how"] == "tp" and p_tp["tp_day"] == coin_tp.index[1] and len(p_tp["pnl"]) == 2
    assert abs(float(p_tp["pnl"].iloc[1]) - (-(60.0 / 90.0 - 1.0))) < 1e-12


def test_partial_tp_halves_exposure_and_applies_maker_credit():
    # Entry 100 -> partial 50% at -35% (lvl=65). Day 0 touches lo=60, closes 70; Day 1 closes 84 (+20% adverse on remaining 50%).
    coin = _make_df([[100, 102, 60, 70], [70, 86, 69, 84]])
    btc = _make_df([[100, 100, 100, 100], [100, 100, 100, 100]])
    p = nqe.simulate_position(coin, btc, {}, {}, coin.index[0], H=2, tp_drop=0.35, tp_frac=0.5)
    assert p["how"] == "time" and p["tp_day"] == coin.index[0] and p["tp_closed_mult"] == 0.5
    assert list(p["mult"]) == [1.0, 0.5]
    # Day 0 gross = 0.5 * (+0.35) + 0.5 * (+0.30) = +0.325; Day 1 gross (per unit mult) = -(84/70 - 1) = -0.20
    assert abs(float(p["pnl"].iloc[0]) - 0.325) < 1e-12
    assert abs(float(p["pnl"].iloc[1]) - (-0.20)) < 1e-12
    net_m, _ = nqe.build_book([p], coin.index, coin_tp_cost=nqe.MAKER_TP)
    net_t, _ = nqe.build_book([p], coin.index, coin_tp_cost=nqe.COIN_SIDE)
    # Maker credit on day 0 = (SLOT * 0.5) * (COIN_SIDE - MAKER_TP)
    expected_diff = nqe.SLOT * 0.5 * (nqe.COIN_SIDE - nqe.MAKER_TP)
    assert abs(float(net_m.iloc[0] - net_t.iloc[0]) - expected_diff) < 1e-12
    assert abs(float(net_m.iloc[1] - net_t.iloc[1])) < 1e-12
