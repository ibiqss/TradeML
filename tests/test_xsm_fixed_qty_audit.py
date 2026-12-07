"""Unit tests for tools/xsm_fixed_qty_audit.py (Pillar 1A True Fixed-Qty XSM Audit)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import xsm_fixed_qty_audit as fqa  # noqa: E402
import xsm_quant_harvest as xqh  # noqa: E402


def _ks(rows, start="2025-01-05"):
    idx = pd.date_range(start, periods=len(rows), freq="D", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def test_short_stop_no_daily_reset_exact_minus_50_pct():
    """Short 100 -> 140 -> 150 must sum to EXACT -0.50 price PnL (not -0.4714), minus exact scaled costs."""
    ks = _ks([
        (100.0, 145.0, 98.0, 140.0),   # h=0: +40% against short -> -0.40 price PnL
        (140.0, 155.0, 138.0, 145.0),  # h=1: hits 150 stop_lvl -> -0.10 price PnL
        (145.0, 146.0, 140.0, 142.0),
    ])
    fd = pd.Series(0.0, index=ks.index)

    # Zero-cost check: pure price PnL sums to EXACT -0.50
    rows_z, st_z = fqa.simulate_leg_fixed_qty(
        ks, fd, ks.index[0], side=-1.0, sigma_30=0.05, tp_mult=None,
        entry_cost=0.0, exit_cost=0.0, stop_slip=0.0,
    )
    assert st_z["how"] == "stop" and st_z["stopped"] is True and len(rows_z) == 2
    assert np.isclose(rows_z[ks.index[0]], -0.40, atol=1e-12)
    assert np.isclose(rows_z[ks.index[1]], -0.10, atol=1e-12)
    assert np.isclose(st_z["tot"], -0.50, atol=1e-12)

    # Contrast with old daily-reset engine (which understated loss as -0.4714...)
    rows_old_z, _ = xqh.simulate_xsm_leg(
        ks, fd, ks.index[0], side=-1.0, sigma_30=0.05, rule=None,
        entry_cost=0.0, exit_cost=0.0, stop_slip=0.0,
    )
    assert np.isclose(sum(rows_old_z.values()), -0.40 - (150.0 / 140.0 - 1.0), atol=1e-12)

    # Default-cost check: entry_cost=0.0005 on 1.0 + stop exit cost=(150/100)*(0.0005+0.0005)=0.0015
    rows_c, st_c = fqa.simulate_leg_fixed_qty(
        ks, fd, ks.index[0], side=-1.0, sigma_30=0.05, tp_mult=None,
    )
    expected_h0 = -0.40 - 0.0005
    expected_h1 = -0.10 - (150.0 / 100.0) * (0.0005 + 0.0005)
    assert np.isclose(rows_c[ks.index[0]], expected_h0, atol=1e-12)
    assert np.isclose(rows_c[ks.index[1]], expected_h1, atol=1e-12)
    assert np.isclose(st_c["tot"], -0.50 - 0.0005 - 0.0015, atol=1e-12)


def test_stop_first_tie_break_on_same_day_dual_touch():
    """When same day touches BOTH STOP50 and LIMIT TP, STOP50 MUST win for both Long and Short."""
    # Long: entry=100, tp_px=130 (dist=0.30), stop_lvl=50 -> bar hits both 140 and 40
    ks_long = _ks([(100.0, 140.0, 40.0, 120.0), (120.0, 125.0, 115.0, 122.0)])
    fd = pd.Series(0.0, index=ks_long.index)
    r_l, st_l = fqa.simulate_leg_fixed_qty(
        ks_long, fd, ks_long.index[0], side=1.0, sigma_30=0.10, tp_mult=3.0,
    )
    assert st_l["stopped"] is True and st_l["tp_fills"] == 0 and st_l["how"] == "stop" and len(r_l) == 1
    # Stop exit cost on closing notional (50/100)*(0.0005+0.0005) = 0.0005
    assert np.isclose(st_l["tot"], -0.50 - 0.0005 - 0.5 * 0.0010, atol=1e-12)

    # Short: entry=100, tp_px=70 (dist=0.30), stop_lvl=150 -> bar hits both 60 and 160
    ks_short = _ks([(100.0, 160.0, 60.0, 80.0), (80.0, 85.0, 75.0, 82.0)])
    r_s, st_s = fqa.simulate_leg_fixed_qty(
        ks_short, fd, ks_short.index[0], side=-1.0, sigma_30=0.10, tp_mult=3.0,
    )
    assert st_s["stopped"] is True and st_s["tp_fills"] == 0 and st_s["how"] == "stop" and len(r_s) == 1
    assert np.isclose(st_s["tot"], -0.50 - 0.0005 - 1.5 * 0.0010, atol=1e-12)


def test_intraday_funding_fraction_half_vs_full_on_tp_and_stop():
    """Funding scales with mark value (pc/entry) and uses intraday_fund_frac on STOP/TP exit days, 1.0 on hold days."""
    # Case 1: TP exit on h=1 after h=0 moved 100 -> 120 (mark ratio = 1.20 on h=1)
    ks_tp = _ks([
        (100.0, 122.0, 99.0, 120.0),   # h=0: TP=130 not hit -> normal hold, f_mult=1.0
        (120.0, 160.0, 118.0, 150.0),  # h=1: TP=120*1.30=156 hit -> intraday_fund_frac applies
    ])
    fd = pd.Series([0.0010, 0.0020], index=ks_tp.index)

    r_half, st_half = fqa.simulate_leg_fixed_qty(
        ks_tp, fd, ks_tp.index[0], side=1.0, sigma_30=0.10, tp_mult=3.0, intraday_fund_frac=0.5,
    )
    r_full, st_full = fqa.simulate_leg_fixed_qty(
        ks_tp, fd, ks_tp.index[0], side=1.0, sigma_30=0.10, tp_mult=3.0, intraday_fund_frac=1.0,
    )
    assert st_half["how"] == "tp" and st_full["how"] == "tp"
    # h=0 must be identical (normal hold day uses 1.0 * fr)
    assert np.isclose(r_half[ks_tp.index[0]], r_full[ks_tp.index[0]], atol=1e-12)
    assert np.isclose(r_half[ks_tp.index[0]], 0.20 - 1.0 * 0.0010 - 0.0005, atol=1e-12)
    # h=1 diff = side * (120/100) * 0.0020 * (1.0 - 0.5) = +0.0012
    assert np.isclose(r_half[ks_tp.index[1]] - r_full[ks_tp.index[1]], 1.2 * 0.0020 * 0.5, atol=1e-12)
    # Exact check of h=1 TP net return: q*(156-120) - (120/100)*0.0020*0.5 - (156/100)*0.00018
    expected_tp_h1 = (156.0 - 120.0) / 100.0 - 1.2 * 0.0020 * 0.5 - 1.56 * 0.00018
    assert np.isclose(r_half[ks_tp.index[1]], expected_tp_h1, atol=1e-12)

    # Case 2: Short STOP exit on h=1 at pc=140 (mark ratio = 1.40)
    ks_stop = _ks([
        (100.0, 145.0, 99.0, 140.0),
        (140.0, 155.0, 138.0, 145.0),
    ])
    rs_half, _ = fqa.simulate_leg_fixed_qty(
        ks_stop, fd, ks_stop.index[0], side=-1.0, sigma_30=0.10, tp_mult=None, intraday_fund_frac=0.5,
    )
    rs_full, _ = fqa.simulate_leg_fixed_qty(
        ks_stop, fd, ks_stop.index[0], side=-1.0, sigma_30=0.10, tp_mult=None, intraday_fund_frac=1.0,
    )
    # For short with positive funding fr=0.0020, full receives +1.4*0.0020, half receives +1.4*0.0010 -> diff = -0.0014
    assert np.isclose(rs_half[ks_stop.index[1]] - rs_full[ks_stop.index[1]], -1.4 * 0.0020 * 0.5, atol=1e-12)


def test_harsh_delist_penalty_and_time_exit_costs_exact():
    """Delist penalty scales with last held mark value (pc/entry); time exit scales with cl/entry."""
    # Delist after h=0 close at 140 (missing h=1 bar)
    ks_del = _ks([(100.0, 142.0, 98.0, 140.0)])
    fd_del = pd.Series([0.0], index=ks_del.index)
    r_1, st_1 = fqa.simulate_leg_fixed_qty(
        ks_del, fd_del, ks_del.index[0], side=1.0, sigma_30=0.05, tp_mult=None, delist_pen=0.01,
    )
    r_30, st_30 = fqa.simulate_leg_fixed_qty(
        ks_del, fd_del, ks_del.index[0], side=1.0, sigma_30=0.05, tp_mult=None, delist_pen=0.30,
    )
    assert st_1["how"] == "delist" and st_30["how"] == "delist" and len(r_30) == 1
    # Mark at delist = 140/100 = 1.40 -> penalty diff = -1.40 * (0.30 - 0.01) = -0.406
    assert np.isclose(st_30["tot"] - st_1["tot"], -1.40 * 0.29, atol=1e-12)
    assert np.isclose(st_30["tot"], 0.40 - 0.0005 - 1.40 * 0.30, atol=1e-12)

    # Full 7-day hold (time exit at h=6 close=160) -> exit cost = (160/100) * exit_cost
    ks_7 = _ks([
        (100.0, 112.0, 98.0, 110.0),
        (110.0, 122.0, 108.0, 120.0),
        (120.0, 132.0, 118.0, 130.0),
        (130.0, 142.0, 128.0, 140.0),
        (140.0, 148.0, 138.0, 145.0),
        (145.0, 152.0, 142.0, 150.0),
        (150.0, 162.0, 148.0, 160.0),
    ])
    fd_7 = pd.Series(0.0, index=ks_7.index)
    r_7, st_7 = fqa.simulate_leg_fixed_qty(
        ks_7, fd_7, ks_7.index[0], side=1.0, sigma_30=0.05, tp_mult=None,
    )
    assert st_7["how"] == "time" and len(r_7) == 7
    assert np.isclose(st_7["tot"], 0.60 - 0.0005 - 1.60 * 0.0005, atol=1e-12)


def test_gap_open_stop_and_directional_drift_measurement():
    """Verify gap-open stop fill/cost scaling and directional drift measurement when TP exits early."""
    # Short gaps up to 170 on h=1 open -> stop_px=170 (not 150) -> price PnL = -0.70, exit cost = 1.70 * 0.0010
    ks_gap = _ks([
        (100.0, 120.0, 99.0, 115.0),
        (170.0, 175.0, 165.0, 168.0),
    ])
    fd_gap = pd.Series(0.0, index=ks_gap.index)
    r_gap, st_gap = fqa.simulate_leg_fixed_qty(
        ks_gap, fd_gap, ks_gap.index[0], side=-1.0, sigma_30=0.10, tp_mult=None,
    )
    assert st_gap["how"] == "stop" and np.isclose(st_gap["tot"], -0.70 - 0.0005 - 1.70 * 0.0010, atol=1e-12)

    # Synthetic Sunday cohort (2022-03-06, weekday=6): 1 Long hits +30% TP on h=0, other 7 hold flat at 100
    idx = pd.date_range("2022-03-06", periods=7, freq="D", tz="UTC")
    flat_df = pd.DataFrame(dict(open=100.0, high=101.0, low=99.0, close=100.0), index=idx)
    tp_df = pd.DataFrame(dict(open=100.0, high=135.0, low=99.0, close=100.0), index=idx)
    ohlc = {f"L{i}": (tp_df if i == 0 else flat_df) for i in range(4)}
    ohlc.update({f"S{i}": flat_df for i in range(4)})
    f_hold = {k: pd.Series(0.0, index=idx) for k in ohlc}
    cohorts = [(idx[0], 6, [f"L{i}" for i in range(4)], [f"S{i}" for i in range(4)], [0.10] * 4, [0.10] * 4)]

    out_base = fqa.run_model(
        cohorts, ohlc, f_hold, idx,
        lambda ks, fd, d0, side, sg: fqa.simulate_leg_fixed_qty(ks, fd, d0, side, sg, tp_mult=None),
    )
    out_tp = fqa.run_model(
        cohorts, ohlc, f_hold, idx,
        lambda ks, fd, d0, side, sg: fqa.simulate_leg_fixed_qty(ks, fd, d0, side, sg, tp_mult=3.0),
    )
    # Baseline has zero drift across all 7 days
    assert out_base["drift_sun"]["nominal"]["mean_abs_net"] == 0.0
    assert out_base["drift_sun"]["tp_active_days"] == 0
    # After L0 fills TP on h=0, h=1..6 (6 of 7 days) hold 3 longs (+0.375) vs 4 shorts (-0.500) -> net = -0.125
    assert out_tp["drift_sun"]["tp_active_days"] == 6
    assert np.isclose(out_tp["drift_sun"]["nominal"]["max_abs_net"], 0.125, atol=1e-12)
    assert np.isclose(out_tp["drift_sun"]["nominal"]["mean_abs_net"], 0.125 * 6.0 / 7.0, atol=1e-4)
    assert np.isclose(out_tp["drift_sun"]["post_tp_days"]["nominal"]["mean_abs_net"], 0.125, atol=1e-12)
