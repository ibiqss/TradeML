"""Unit tests for tools/nl_fixed_qty_audit.py (Fixed-Qty PnL math, funding/exit fees, Delta-MIN_NOTIONAL)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nl_fixed_qty_audit as nfqa  # noqa: E402
import nl_quant_exits as nqe  # noqa: E402


def _make_df(rows, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(rows), freq="D", tz="UTC")
    return pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close"])


def test_fixed_qty_tp50_no_daily_reset_inflation():
    # Coin short 100 -> 60 -> 50 (TP50), hedge flat at 100, zero funding
    coin = _make_df([
        [100.0, 102.0, 58.0, 60.0],
        [60.0, 62.0, 48.0, 52.0],
        [52.0, 54.0, 49.0, 51.0],
    ])
    hedge = _make_df([[100.0, 100.0, 100.0, 100.0]] * 3)
    E = coin.index[0]

    p_fq = nfqa.simulate_nl_fixed_qty(coin, hedge, {}, {}, E, H=5, tp_drop=0.50)
    assert p_fq is not None
    assert p_fq["how"] == "tp"
    assert p_fq["tp_day"] == coin.index[1]
    assert len(p_fq["pnl"]) == 2
    assert abs(float(p_fq["price_pnl"].sum()) - 0.50) < 1e-12
    assert abs(float(p_fq["pnl"].sum()) - 0.50) < 1e-12
    assert abs(p_fq["exit_c_notional"] - 0.50) < 1e-12
    assert abs(p_fq["exit_h_notional"] - 1.00) < 1e-12

    # Contrast: old daily-reset simulator inflates 100 -> 60 -> 50 to +0.40 + 0.16667 = +0.56667
    p_old = nqe.simulate_position(coin, hedge, {}, {}, E, H=5, tp_drop=0.50)
    assert abs(float(p_old["pnl"].sum()) - (0.40 + 1.0 / 6.0)) < 1e-12


def test_fixed_qty_stop_books_exact_minus_50pct():
    # Coin short stop 100 -> 140 -> 150, hedge flat at 100, zero funding
    coin = _make_df([
        [100.0, 142.0, 99.0, 140.0],
        [140.0, 152.0, 139.0, 148.0],
        [148.0, 155.0, 145.0, 150.0],
    ])
    hedge = _make_df([[100.0, 100.0, 100.0, 100.0]] * 3)
    E = coin.index[0]

    p_fq = nfqa.simulate_nl_fixed_qty(coin, hedge, {}, {}, E, H=5, tp_drop=0.50, stop_slip=0.0015)
    assert p_fq is not None
    assert p_fq["how"] == "stop"
    assert len(p_fq["pnl"]) == 2
    assert abs(float(p_fq["price_pnl"].sum()) - (-0.50)) < 1e-12
    assert abs(float(p_fq["pnl"].sum()) - (-0.50)) < 1e-12
    assert abs(p_fq["exit_c_notional"] - 1.50) < 1e-12

    # Stop-first tie-break: day hitting both stop=150 and tp=50 exits as stop at -0.50
    coin_both = _make_df([[100.0, 155.0, 45.0, 70.0], [70.0, 72.0, 68.0, 70.0]])
    p_both = nfqa.simulate_nl_fixed_qty(coin_both, hedge.iloc[:2], {}, {}, E, H=5, tp_drop=0.50)
    assert p_both["how"] == "stop"
    assert abs(float(p_both["price_pnl"].sum()) - (-0.50)) < 1e-12


def test_delta_min_notional_drops_2usd_on_200_and_allows_15usd_on_5000():
    # Single-order filter:
    # $2 adjustment on $200 equity (|0.10 - 0.09| * 200 = $2 < $5) -> DROPPED
    w2, ok2 = nfqa.apply_delta_min_notional(w_prev=0.10, w_target=0.09, eq=200.0, min_notional=5.0)
    assert not ok2 and abs(w2 - 0.10) < 1e-12

    # $15 adjustment on $5,000 equity (|0.10 - 0.097| * 5000 = $15 >= $5) -> ALLOWED
    w15, ok15 = nfqa.apply_delta_min_notional(w_prev=0.10, w_target=0.097, eq=5000.0, min_notional=5.0)
    assert ok15 and abs(w15 - 0.097) < 1e-12

    # Full exit (w_target == 0.0) always passes (reduceOnly) even on $200 equity
    w_exit, ok_exit = nfqa.apply_delta_min_notional(w_prev=0.01, w_target=0.0, eq=200.0, min_notional=5.0)
    assert ok_exit and w_exit == 0.0

    # Portfolio stateful check:
    # Entry weight 0.10 -> Day 1 weight 0.09 (delta = 0.01 -> $2 on $200, $50 on $5000)
    # -> Day 2 weight 0.093 (from 0.10 still $1.40 on $200 -> dropped; from 0.09 on $5000 is $15 -> allowed!)
    coin = _make_df([[100.0, 100.0, 100.0, 100.0]] * 3)
    hedge = _make_df([[100.0, 100.0, 100.0, 100.0]] * 3)
    p = nfqa.simulate_nl_fixed_qty(coin, hedge, {}, {}, coin.index[0], H=3, tp_drop=None)
    w_targ = pd.DataFrame({0: [0.10, 0.09, 0.093]}, index=coin.index)

    w_200, st_200 = nfqa.simulate_min_notional_execution([p], w_targ, eq=200.0, min_coin=5.0, min_hedge=5.0, mode="coin5_only")
    assert st_200["entries_blocked"] == 0
    assert st_200["rebal_attempted"] == 2
    assert st_200["rebal_dropped"] == 2
    assert list(w_200[0].round(6)) == [0.10, 0.10, 0.10]

    w_5k, st_5k = nfqa.simulate_min_notional_execution([p], w_targ, eq=5000.0, min_coin=5.0, min_hedge=5.0, mode="coin5_only")
    assert st_5k["entries_blocked"] == 0
    assert st_5k["rebal_attempted"] == 2
    assert st_5k["rebal_dropped"] == 0
    assert list(w_5k[0].round(6)) == [0.10, 0.09, 0.093]


def test_funding_mark_notional_proration_and_book_unit_net_parity():
    # Day 0: coin 100 -> 80, hedge 100 -> 110, normal funding = +0.8*(0.001) - 1.1*(0.0002) on day 1
    # Day 1: coin hits TP=50 -> intraday_fund_frac=0.5 prorates day 1 funding!
    coin = _make_df([[100.0, 101.0, 79.0, 80.0], [80.0, 81.0, 49.0, 55.0]])
    hedge = _make_df([[100.0, 105.0, 99.0, 110.0], [110.0, 115.0, 108.0, 120.0]])
    fc = pd.Series([0.001, 0.002], index=coin.index)
    fh = pd.Series([0.0002, 0.0004], index=coin.index)

    p = nfqa.simulate_nl_fixed_qty(coin, hedge, fc, fh, coin.index[0], H=2, tp_drop=0.50, intraday_fund_frac=0.5)
    assert p["how"] == "tp"
    # Day 0 fund: +1.0 * 0.001 - 1.0 * 0.0002 = +0.0008
    # Day 1 fund: 0.5 * (0.8 * 0.002 - 1.1 * 0.0004) = 0.5 * (0.0016 - 0.00044) = +0.00058
    assert abs(float(p["fund_pnl"].iloc[0]) - 0.0008) < 1e-12
    assert abs(float(p["fund_pnl"].iloc[1]) - 0.00058) < 1e-12

    # Book with single unit position (SLOT override via w_override=1.0) must match unit_net_fixed_qty
    w1 = pd.DataFrame({0: [1.0, 1.0]}, index=coin.index)
    net_s, _, _ = nfqa.build_fixed_qty_book([p], coin.index, w_override=w1)
    u_net = nfqa.unit_net_fixed_qty(p)
    assert abs(float(net_s.sum()) - u_net) < 1e-12
