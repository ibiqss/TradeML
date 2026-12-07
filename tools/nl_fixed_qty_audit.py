"""Pillar 1B: True Fixed-Contract-Quantity (Fixed-Qty) & Delta-MIN_NOTIONAL Reality Audit for Motor 3 (NL_D10_H28).

Replaces daily-reset simple-return aggregation (which implicitly re-leverages/resets notional every day)
with exact fixed-contract-quantity accounting, mark-to-market exit/rebalance fees, prorated intraday
funding, stop-slippage stress, and realistic Binance MIN_NOTIONAL ($5 coin / $50 BTC / $20 ETH / $5 SOL)
order filtering for $200, $1,000, and $5,000 accounts.

Outputs:
  - analysis/reports/quant_audit_20261206/nl_fixed_qty_audit.json
  - analysis/reports/quant_audit_20261206/nl_fixed_qty_audit.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import new_listing_study as nls  # noqa: E402
import nl_dd_control as ndc  # noqa: E402
import nl_quant_exits as nqe  # noqa: E402
import research_core as rc  # noqa: E402

OUT_DIR = ROOT / "analysis/reports/quant_audit_20261206"
DAY = pd.Timedelta(1, unit="D")
SEED = nqe.SEED
BOOT = nqe.BOOT

HEDGES = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
MIN_NOTIONAL_COIN = 5.0
MIN_NOTIONAL_HEDGE = {
    "BTCUSDT": 50.0,
    "ETHUSDT": 20.0,
    "SOLUSDT": 5.0,
}
ACCOUNT_SIZES = (200.0, 1000.0, 5000.0)
STOP_SLIP_STRESS_BPS = (0, 15, 100, 300)


def simulate_nl_fixed_qty(
    cm: pd.DataFrame | dict,
    hm: pd.DataFrame | dict,
    fcm,
    fhm,
    E: pd.Timestamp,
    H: int = nqe.H_DAYS,
    stop: float = nls.STOP,
    tp_drop: float | None = None,
    stop_slip: float = 0.0015,
    intraday_fund_frac: float = 0.5,
) -> dict | None:
    """Simulate a single NL short-coin / long-hedge position with true fixed contract quantities.

    At entry E 00:00 UTC:
      q_c = -1.0 / entry_c (short 1.0 initial unit notional of coin)
      q_h = +1.0 / entry_h (long 1.0 initial unit notional of hedge)

    NO daily notional reset: PnL each day is q_c * dP_c + q_h * dP_h plus funding on start-of-day
    mark notional (+(pc/entry_c)*fr_c - (pb/entry_h)*fr_h, prorated by intraday_fund_frac on
    stop or TP exit days). Exact exit notional ratios (exit_c_notional, exit_h_notional) and
    start-of-day mark ratios (mark_c, mark_h) are returned for exact fee/rebalance accounting.
    """
    cm_map = cm if isinstance(cm, dict) else nqe._to_map(cm)
    hm_map = hm if isinstance(hm, dict) else nqe._to_map(hm)
    if E not in cm_map or E not in hm_map:
        return None

    entry_c = float(cm_map[E][0])
    entry_h = float(hm_map[E][0])
    if not (np.isfinite(entry_c) and entry_c > 0.0 and np.isfinite(entry_h) and entry_h > 0.0):
        return None

    q_c = -1.0 / entry_c
    q_h = 1.0 / entry_h
    pc, pb = entry_c, entry_h
    stop_lvl = entry_c * float(stop)
    tp_lvl = entry_c * (1.0 - float(tp_drop)) if tp_drop is not None else None

    fcm_d = fcm if isinstance(fcm, dict) else (fcm.to_dict() if fcm is not None and len(fcm) else {})
    fhm_d = fhm if isinstance(fhm, dict) else (fhm.to_dict() if fhm is not None and len(fhm) else {})

    pnl_rows: dict[pd.Timestamp, float] = {}
    price_pnl_rows: dict[pd.Timestamp, float] = {}
    fund_pnl_rows: dict[pd.Timestamp, float] = {}
    mark_c_rows: dict[pd.Timestamp, float] = {}
    mark_h_rows: dict[pd.Timestamp, float] = {}

    how = "time"
    tp_day = None
    exit_px_c = entry_c
    exit_px_h = entry_h

    for i in range(H):
        t = E + i * DAY
        bar = cm_map.get(t)
        if bar is None:
            how = "delist"
            break

        o, hi, lo, cl = float(bar[0]), float(bar[1]), float(bar[2]), float(bar[3])
        hbar = hm_map.get(t)
        cb = float(hbar[3]) if (hbar is not None and np.isfinite(hbar[3])) else pb

        fr_c_raw = fcm_d.get(t, 0.0)
        fr_h_raw = fhm_d.get(t, 0.0)
        fr_c = float(fr_c_raw) if np.isfinite(fr_c_raw) else 0.0
        fr_h = float(fr_h_raw) if np.isfinite(fr_h_raw) else 0.0

        mark_c_start = pc / entry_c
        mark_h_start = pb / entry_h
        mark_c_rows[t] = mark_c_start
        mark_h_rows[t] = mark_h_start
        full_fund = mark_c_start * fr_c - mark_h_start * fr_h

        # 1) Stop check FIRST (conservative stop-first tie-break)
        stop_hit = (i > 0 and o >= stop_lvl) or hi >= stop_lvl
        if stop_hit:
            px = o if (i > 0 and o >= stop_lvl) else stop_lvl
            coin_pnl = q_c * (px - pc)
            hedge_pnl = q_h * (cb - pb)
            fund_pnl = intraday_fund_frac * full_fund
            price_pnl_rows[t] = coin_pnl + hedge_pnl
            fund_pnl_rows[t] = fund_pnl
            pnl_rows[t] = coin_pnl + hedge_pnl + fund_pnl
            exit_px_c, exit_px_h = px, cb
            how = "stop"
            break

        # 2) TP check SECOND
        if tp_lvl is not None and lo <= tp_lvl:
            tp_px = tp_lvl
            coin_pnl = q_c * (tp_px - pc)
            hedge_pnl = q_h * (cb - pb)
            fund_pnl = intraday_fund_frac * full_fund
            price_pnl_rows[t] = coin_pnl + hedge_pnl
            fund_pnl_rows[t] = fund_pnl
            pnl_rows[t] = coin_pnl + hedge_pnl + fund_pnl
            exit_px_c, exit_px_h = tp_px, cb
            tp_day = t
            how = "tp"
            break

        # 3) Normal hold day
        coin_pnl = q_c * (cl - pc)
        hedge_pnl = q_h * (cb - pb)
        price_pnl_rows[t] = coin_pnl + hedge_pnl
        fund_pnl_rows[t] = full_fund
        pnl_rows[t] = coin_pnl + hedge_pnl + full_fund
        pc, pb = cl, cb
        exit_px_c, exit_px_h = cl, cb

    if not pnl_rows:
        return None

    idx = pd.Index(pnl_rows.keys())
    return dict(
        pnl=pd.Series(pnl_rows, dtype=float),
        price_pnl=pd.Series(price_pnl_rows, dtype=float),
        fund_pnl=pd.Series(fund_pnl_rows, dtype=float),
        mark_c=pd.Series(mark_c_rows, dtype=float),
        mark_h=pd.Series(mark_h_rows, dtype=float),
        mult=pd.Series(1.0, index=idx, dtype=float),
        how=how,
        tp_day=tp_day,
        tp_closed_mult=1.0 if how == "tp" else 0.0,
        entry_c=entry_c,
        entry_h=entry_h,
        exit_c_notional=float(exit_px_c / entry_c),
        exit_h_notional=float(exit_px_h / entry_h),
        stop_slip=float(stop_slip),
    )


def unit_net_fixed_qty(
    p: dict,
    coin_tp_cost: float = nqe.MAKER_TP,
    coin_side: float = nqe.COIN_SIDE,
    hedge_side: float = nqe.HEDGE_SIDE,
    delist_pen: float = nqe.DELIST_PEN,
    cost_mult: float = 1.0,
) -> float:
    """Exact per-event unit net return with exit fees proportional to exit notional ratios."""
    gross = float(p["pnl"].sum())
    entry_cost = (coin_side + hedge_side) * cost_mult
    if p["how"] == "tp":
        coin_exit_rate = coin_tp_cost
    elif p["how"] == "stop":
        coin_exit_rate = coin_side + p["stop_slip"]
    else:
        coin_exit_rate = coin_side
    exit_cost = (p["exit_c_notional"] * coin_exit_rate + p["exit_h_notional"] * hedge_side) * cost_mult
    pen = (p["exit_c_notional"] * delist_pen) if p["how"] == "delist" else 0.0
    return gross - entry_cost - exit_cost - pen


def compute_target_weights(
    positions: list[dict],
    days: pd.DatetimeIndex,
    entry_mults: list[float] | None = None,
    daily_scale: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute target slot-unit weights (days x n_pos), matching nl_dd_control weight capping."""
    if not positions:
        return pd.DataFrame(index=days, dtype=float)
    em = entry_mults if entry_mults is not None else [1.0] * len(positions)
    raw_w = pd.DataFrame({i: p["mult"] * float(em[i]) * nqe.SLOT for i, p in enumerate(positions)}).reindex(days)
    gross_raw = raw_w.fillna(0.0).sum(axis=1)
    cap_factor = np.minimum(1.0, 1.0 / gross_raw.replace(0.0, np.nan))
    w = raw_w.mul(cap_factor, axis=0)
    if daily_scale is not None:
        w = w.mul(daily_scale.reindex(days).fillna(1.0), axis=0)
    return w.fillna(0.0)


def build_fixed_qty_book(
    positions: list[dict],
    days: pd.DatetimeIndex,
    entry_mults: list[float] | None = None,
    daily_scale: pd.Series | None = None,
    w_override: pd.DataFrame | None = None,
    coin_tp_cost: float = nqe.MAKER_TP,
    coin_side: float = nqe.COIN_SIDE,
    hedge_side: float = nqe.HEDGE_SIDE,
    delist_pen: float = nqe.DELIST_PEN,
    cost_mult: float = 1.0,
) -> tuple[pd.Series, pd.DataFrame, dict]:
    """Portfolio daily net for fixed-qty positions with exact mark-weighted rebalance & exit costs."""
    if not positions:
        empty_w = pd.DataFrame(index=days, dtype=float)
        return pd.Series(0.0, index=days), empty_w, dict(ann_turnover=0.0, avg_gross=0.0, total_cost_pct=0.0)

    wf = (w_override.reindex(days).fillna(0.0) if w_override is not None
          else compute_target_weights(positions, days, entry_mults=entry_mults, daily_scale=daily_scale))

    n_days, n_pos = len(days), len(positions)
    w_mat = wf.to_numpy(dtype=float)

    pnl_mat = pd.DataFrame({i: p["pnl"] for i, p in enumerate(positions)}).reindex(days).fillna(0.0).to_numpy(dtype=float)
    mc_mat = pd.DataFrame({i: p["mark_c"] for i, p in enumerate(positions)}).reindex(days).fillna(1.0).to_numpy(dtype=float)
    mh_mat = pd.DataFrame({i: p["mark_h"] for i, p in enumerate(positions)}).reindex(days).fillna(1.0).to_numpy(dtype=float)
    act_mat = pd.DataFrame({i: pd.Series(1.0, index=p["pnl"].index) for i, p in enumerate(positions)}).reindex(days).notna().to_numpy(dtype=bool)

    gross = (w_mat * pnl_mat).sum(axis=1)
    cost = np.zeros(n_days, dtype=float)
    pen = np.zeros(n_days, dtype=float)
    turnover_notional = np.zeros(n_days, dtype=float)

    w_prev = np.vstack([np.zeros((1, n_pos), dtype=float), w_mat[:-1]])

    # Entry & hold-day rebalance trades (at day t open, mark ratios mc_mat / mh_mat)
    entering = act_mat & (w_mat > 0.0) & (w_prev == 0.0)
    rebalancing = act_mat & (w_mat > 0.0) & (w_prev > 0.0)

    dw_entry = np.where(entering, w_mat, 0.0)
    dw_rebal = np.where(rebalancing, np.abs(w_mat - w_prev), 0.0)

    # Entry notional is 1.0 on both legs; hold-day rebalance trades current mark notional
    coin_open_tr = dw_entry + dw_rebal * mc_mat
    hedge_open_tr = dw_entry + dw_rebal * mh_mat
    cost += (coin_open_tr.sum(axis=1) * coin_side + hedge_open_tr.sum(axis=1) * hedge_side) * cost_mult
    turnover_notional += 0.5 * (coin_open_tr.sum(axis=1) + hedge_open_tr.sum(axis=1))

    # Exit trades on each position's last active day (if position actually opened/held > 0)
    day_to_idx = {d: idx for idx, d in enumerate(days)}
    for i, p in enumerate(positions):
        last_d = p["pnl"].index[-1]
        if last_d not in day_to_idx:
            continue
        di = day_to_idx[last_d]
        w_last = float(w_mat[di, i])
        if w_last <= 0.0:
            continue
        c_not = w_last * p["exit_c_notional"]
        h_not = w_last * p["exit_h_notional"]
        if p["how"] == "tp":
            c_rate = coin_tp_cost
        elif p["how"] == "stop":
            c_rate = coin_side + p["stop_slip"]
        else:
            c_rate = coin_side
        cost[di] += (c_not * c_rate + h_not * hedge_side) * cost_mult
        turnover_notional[di] += 0.5 * (c_not + h_not)
        if p["how"] == "delist":
            pen[di] += c_not * delist_pen

    net = pd.Series(gross - cost - pen, index=days, dtype=float).fillna(0.0)
    yrs = len(days) / 365.0
    stats = dict(
        ann_turnover=round(float(turnover_notional.sum() / yrs), 2) if yrs > 0 else 0.0,
        avg_gross=round(float(w_mat.sum(axis=1).mean()), 3),
        total_cost_pct=round(float(cost.sum() * 100.0), 2),
        total_pen_pct=round(float(pen.sum() * 100.0), 2),
    )
    return net, wf, stats


def apply_delta_min_notional(
    w_prev: float,
    w_target: float,
    eq: float,
    min_notional: float,
) -> tuple[float, bool]:
    """Filter a single order against Binance MIN_NOTIONAL.

    - Closing to 0.0 (`w_target <= 0`) always passes (reduceOnly full close is exempt).
    - Entry (`w_prev <= 0 < w_target`): blocked if `w_target * eq < min_notional`.
    - Continuing hold-day rebalance (`w_prev > 0` and `w_target > 0`):
      if `|w_target - w_prev| * eq < min_notional`, the delta is DROPPED and `w_prev` is retained.
    Returns (executed_weight, order_executed).
    """
    if w_target <= 0.0:
        return 0.0, (w_prev > 0.0)
    if w_prev <= 0.0:
        if w_target * eq < min_notional:
            return 0.0, False
        return float(w_target), True
    delta = abs(w_target - w_prev)
    if delta <= 1e-12:
        return float(w_prev), False
    if delta * eq < min_notional:
        return float(w_prev), False
    return float(w_target), True


def simulate_min_notional_execution(
    positions: list[dict],
    w_target: pd.DataFrame,
    eq: float,
    min_coin: float,
    min_hedge: float,
    mode: str = "coin5_batched_hedge",
) -> tuple[pd.DataFrame, dict]:
    """Simulate dropping sub-MIN_NOTIONAL entries/daily rebalances across the portfolio.

    Modes:
      - 'coin5_only': each coin order checks `|dw| * eq >= min_coin` ($5).
      - 'paired_slot': each position's entry & rebalance checks `|dw| * eq >= max(min_coin, min_hedge)`.
      - 'coin5_batched_hedge': each coin checks `min_coin` ($5), and day-level net hedge order
        `|sum_i dw_i| * eq` must also clear `min_hedge` ($50 BTC / $20 ETH / $5 SOL); if the net
        hedge delta at 00:00 UTC is < min_hedge, today's entries/rebalances cannot clear Binance's
        hedge MIN_NOTIONAL and are dropped.
    """
    days = w_target.index
    n_days, n_pos = w_target.shape
    wt = w_target.to_numpy(dtype=float)

    entry_mat = np.zeros((n_days, n_pos), dtype=bool)
    hold_mat = np.zeros((n_days, n_pos), dtype=bool)
    day_to_idx = {d: idx for idx, d in enumerate(days)}
    for i, p in enumerate(positions):
        d0, d1 = p["pnl"].index[0], p["pnl"].index[-1]
        if d0 in day_to_idx and d1 in day_to_idx:
            e_i, l_i = day_to_idx[d0], day_to_idx[d1]
            entry_mat[e_i, i] = True
            if l_i > e_i:
                hold_mat[e_i + 1 : l_i + 1, i] = True

    wt_prev = np.vstack([np.zeros((1, n_pos), dtype=float), wt[:-1]])
    ideal_entry_mask = entry_mat & (wt > 0.0)
    ideal_rebal_mask = hold_mat & (wt > 0.0) & (wt_prev > 0.0) & (np.abs(wt - wt_prev) > 1e-12)

    ideal_entry_dol = wt[ideal_entry_mask] * eq
    ideal_entry_orders = int(ideal_entry_dol.size)
    ideal_entry_lt_coin = int((ideal_entry_dol < min_coin).sum())
    ideal_entry_lt_hedge = int((ideal_entry_dol < min_hedge).sum())

    ideal_rebal_dol = np.abs(wt - wt_prev)[ideal_rebal_mask] * eq
    ideal_rebal_orders = int(ideal_rebal_dol.size)
    ideal_rebal_lt_coin = int((ideal_rebal_dol < min_coin).sum())
    ideal_rebal_lt_hedge = int((ideal_rebal_dol < min_hedge).sum())

    any_rebal_day = ideal_rebal_mask.any(axis=1)
    net_rebal_dw_day = np.where(ideal_rebal_mask, wt - wt_prev, 0.0).sum(axis=1)
    ideal_net_hedge_rebal_days = int(any_rebal_day.sum())
    ideal_net_hedge_rebal_lt = int((np.abs(net_rebal_dw_day[any_rebal_day]) * eq < min_hedge).sum())

    # Stateful execution simulation (vectorized per-day across positions)
    w_exec = np.zeros((n_days, n_pos), dtype=float)
    blocked = np.zeros(n_pos, dtype=bool)
    entries_total = 0
    entries_blocked = 0
    rebal_attempted = 0
    rebal_dropped = 0
    rebal_executed = 0

    eff_single_min = min_coin if mode in ("coin5_only", "coin5_batched_hedge") else max(min_coin, min_hedge)

    for t in range(n_days):
        w_prev = w_exec[t - 1] if t > 0 else np.zeros(n_pos, dtype=float)
        wt_t = wt[t]
        is_entry = entry_mat[t] & (wt_t > 0.0)
        is_hold_active = hold_mat[t] & (wt_t > 0.0) & (~blocked) & (w_prev > 0.0)
        is_rebal = is_hold_active & (np.abs(wt_t - w_prev) > 1e-12)

        prop = np.zeros(n_pos, dtype=float)
        # Continuing unchanged positions
        unchanged = is_hold_active & (~is_rebal)
        prop[unchanged] = w_prev[unchanged]

        # Entries
        if is_entry.any():
            entry_ok = is_entry & ((wt_t * eq) >= eff_single_min)
            prop[entry_ok] = wt_t[entry_ok]
            blocked[is_entry & (~entry_ok)] = True

        # Hold-day rebalances
        if is_rebal.any():
            rebal_ok = is_rebal & ((np.abs(wt_t - w_prev) * eq) >= eff_single_min)
            prop[rebal_ok] = wt_t[rebal_ok]
            rebal_keep = is_rebal & (~rebal_ok)
            prop[rebal_keep] = w_prev[rebal_keep]

        # Batched hedge filter across day t's active entries + hold rebalances
        if mode == "coin5_batched_hedge" and (is_entry.any() or is_rebal.any()):
            adj_mask = is_entry | is_rebal
            net_dw = float((prop[adj_mask] - w_prev[adj_mask]).sum())
            if abs(net_dw) > 1e-12 and abs(net_dw) * eq < min_hedge:
                # First drop hold-day rebalances so a small rebalance cannot veto a valid >= min_hedge entry
                prop[is_rebal] = w_prev[is_rebal]
                if is_entry.any():
                    entry_net_dw = float((prop[is_entry] - w_prev[is_entry]).sum())
                    if abs(entry_net_dw) > 1e-12 and abs(entry_net_dw) * eq < min_hedge:
                        prop[is_entry] = 0.0
                        blocked[is_entry] = True

        if is_entry.any():
            entries_total += int(is_entry.sum())
            entries_blocked += int((prop[is_entry] <= 0.0).sum())
        if is_rebal.any():
            n_reb = int(is_rebal.sum())
            n_drop = int((np.abs(prop[is_rebal] - w_prev[is_rebal]) <= 1e-12).sum())
            rebal_attempted += n_reb
            rebal_dropped += n_drop
            rebal_executed += (n_reb - n_drop)

        w_exec[t] = prop

    stats = dict(
        eq=eq,
        mode=mode,
        min_coin=min_coin,
        min_hedge=min_hedge,
        ideal_entry_orders=ideal_entry_orders,
        ideal_entry_lt_coin_pct=round(100.0 * ideal_entry_lt_coin / ideal_entry_orders, 2) if ideal_entry_orders else 0.0,
        ideal_entry_lt_hedge_pct=round(100.0 * ideal_entry_lt_hedge / ideal_entry_orders, 2) if ideal_entry_orders else 0.0,
        ideal_rebal_orders=ideal_rebal_orders,
        ideal_rebal_lt_coin_pct=round(100.0 * ideal_rebal_lt_coin / ideal_rebal_orders, 2) if ideal_rebal_orders else 0.0,
        ideal_rebal_lt_hedge_pct=round(100.0 * ideal_rebal_lt_hedge / ideal_rebal_orders, 2) if ideal_rebal_orders else 0.0,
        ideal_net_hedge_rebal_days=ideal_net_hedge_rebal_days,
        ideal_net_hedge_rebal_lt_pct=round(100.0 * ideal_net_hedge_rebal_lt / ideal_net_hedge_rebal_days, 2) if ideal_net_hedge_rebal_days else 0.0,
        entries_total=entries_total,
        entries_blocked=entries_blocked,
        entries_blocked_pct=round(100.0 * entries_blocked / entries_total, 2) if entries_total else 0.0,
        rebal_attempted=rebal_attempted,
        rebal_dropped=rebal_dropped,
        rebal_executed=rebal_executed,
        rebal_dropped_pct=round(100.0 * rebal_dropped / rebal_attempted, 2) if rebal_attempted else 0.0,
    )
    return pd.DataFrame(w_exec, index=days, columns=w_target.columns), stats


def full_metrics(x: pd.Series) -> dict:
    """Reuse nl_quant_exits.metrics + add CAGR, annualized vol, and Calmar."""
    m = nqe.metrics(x)
    cagr = ndc.cagr_pct(x)
    vol = round(float(x.std(ddof=1) * np.sqrt(365.0) * 100.0), 1)
    calmar = round(cagr / abs(m["dd_pct"]), 2) if m["dd_pct"] < 0 else 0.0
    m.update(cagr_pct=cagr, ann_vol_pct=vol, calmar=calmar)
    return m


def year_by_year_table(
    positions: list[dict],
    events: list[tuple],
    daily_net: pd.Series,
    unit_nets: list[float],
) -> dict[str, dict]:
    """Compute year-by-year (2022..2026) event counts, mean/median bps, hit %, Sharpe, DD, total %."""
    ev_df = pd.DataFrame(
        dict(
            year=[str(E.year) for _, _, E in events],
            bps=[u * 1e4 for u in unit_nets],
        )
    )
    out = {}
    for yr in ("2022", "2023", "2024", "2025", "2026"):
        sub_ev = ev_df[ev_df["year"] == yr]
        sub_d = daily_net[daily_net.index.year == int(yr)]
        eq = (1.0 + sub_d.fillna(0.0)).cumprod()
        path = np.r_[1.0, eq.to_numpy(dtype=float)]
        dd = path / np.maximum.accumulate(path) - 1.0
        sh = rc.sharpe(sub_d)
        out[yr] = dict(
            events=int(len(sub_ev)),
            mean_bps=round(float(sub_ev["bps"].mean()), 1) if len(sub_ev) else 0.0,
            median_bps=round(float(sub_ev["bps"].median()), 1) if len(sub_ev) else 0.0,
            hit_pct=round(float((sub_ev["bps"] > 0).mean() * 100.0), 1) if len(sub_ev) else 0.0,
            sharpe=round(float(sh), 3) if np.isfinite(sh) else 0.0,
            dd_pct=round(float(dd.min() * 100.0), 1) if len(dd) else 0.0,
            tot_pct=round(float((eq.iloc[-1] - 1.0) * 100.0), 1) if len(eq) else 0.0,
        )
    return out


def run_positions_fixed_qty(
    KM: dict,
    FDM: dict,
    events: list[tuple],
    hedge_sym: str,
    tp_drop: float | None = None,
    stop_slip: float = 0.0015,
    intraday_fund_frac: float = 0.5,
) -> list[dict]:
    hm = KM[hedge_sym]
    fh = FDM[hedge_sym]
    out = []
    for s, _, E in events:
        p = simulate_nl_fixed_qty(
            KM[s], hm, FDM.get(s, {}), fh, E,
            H=nqe.H_DAYS, stop=nls.STOP, tp_drop=tp_drop,
            stop_slip=stop_slip, intraday_fund_frac=intraday_fund_frac,
        )
        if p is None:
            raise RuntimeError(f"Missing fixed-qty simulation for {s} on {E} with {hedge_sym}")
        out.append(p)
    return out


def run_audit() -> dict:
    K, F = nqe.load_data()
    KM = {s: nqe._to_map(d) for s, d in K.items()}
    FDM = {s: nls.daily_funding(r).to_dict() for s, r in F.items()}
    days = pd.date_range(rc.SEL0, rc.END - DAY, freq="D")
    events = nqe.eligible_events(K, F)
    entry_dates = [E for _, _, E in events]
    pre_sigs = [ndc.pre_entry_sigma(K[s], L, E) for s, L, E in events]

    # Verify parity with existing daily-reset baseline NL_D10_H28 & NL_TP50
    old_base_btc, _, _, _ = nqe.run_rule(K, KM, FDM, F, events, days, hedge_sym="BTCUSDT", tp_drop=None)
    ref_base = pd.read_csv(ROOT / "analysis/reports/new_listing_20261122/raw/new_listing_daily.csv", index_col=0, parse_dates=True)["NL_D10_H28"].reindex(days).fillna(0.0)
    parity_base_err = float((old_base_btc - ref_base).abs().max())
    assert parity_base_err < 1e-12, f"Old NL_BASE parity error: {parity_base_err}"

    old_tp50_btc, _, _, _ = nqe.run_rule(K, KM, FDM, F, events, days, hedge_sym="BTCUSDT", tp_drop=0.50)
    ref_tp50 = pd.read_csv(ROOT / "analysis/reports/nl_quant_exits_20261206/raw/nl_quant_exits_daily.csv", index_col=0, parse_dates=True)["NL_TP50"].reindex(days).fillna(0.0)
    parity_tp50_err = float((old_tp50_btc - ref_tp50).abs().max())
    assert parity_tp50_err < 1e-12, f"Old NL_TP50 parity error: {parity_tp50_err}"

    sec_a = {}
    sec_b = {}
    sec_c = {}
    sec_d = {}
    sec_e = {}

    for hedge_sym in HEDGES:
        # ---- (a) Fixed-Qty NL_BASE vs Old daily-reset NL_BASE ----
        old_base_net, _, _, old_base_rows = nqe.run_rule(K, KM, FDM, F, events, days, hedge_sym=hedge_sym, tp_drop=None)
        old_pos_base = [nqe.simulate_position(KM[s], KM[hedge_sym], FDM.get(s, {}), FDM[hedge_sym], E, nqe.H_DAYS, nls.STOP, tp_drop=None) for s, _, E in events]
        old_base_unets = [nqe.unit_net(p, coin_tp_cost=nqe.MAKER_TP) for p in old_pos_base]

        fq_base_0_pos = run_positions_fixed_qty(KM, FDM, events, hedge_sym, tp_drop=None, stop_slip=0.0)
        fq_base_0_net, _, fq_base_0_ts = build_fixed_qty_book(fq_base_0_pos, days, coin_tp_cost=nqe.COIN_SIDE)
        fq_base_0_unets = [unit_net_fixed_qty(p, coin_tp_cost=nqe.COIN_SIDE) for p in fq_base_0_pos]

        fq_base_15_pos = run_positions_fixed_qty(KM, FDM, events, hedge_sym, tp_drop=None, stop_slip=0.0015)
        fq_base_15_net, _, fq_base_15_ts = build_fixed_qty_book(fq_base_15_pos, days, coin_tp_cost=nqe.COIN_SIDE)
        fq_base_15_unets = [unit_net_fixed_qty(p, coin_tp_cost=nqe.COIN_SIDE) for p in fq_base_15_pos]

        dsh_a0, p_a0 = nqe.paired_month_block_p(fq_base_0_net, old_base_net, reps=BOOT, seed=SEED)
        dsh_a15, p_a15 = nqe.paired_month_block_p(fq_base_15_net, old_base_net, reps=BOOT, seed=SEED)

        sec_a[hedge_sym] = {
            "OLD_DAILY_RESET_NL_BASE": dict(
                metrics=full_metrics(old_base_net),
                mean_bps=round(float(np.mean(old_base_unets) * 1e4), 1),
                median_bps=round(float(np.median(old_base_unets) * 1e4), 1),
                hit_pct=round(float((np.asarray(old_base_unets) > 0).mean() * 100.0), 1),
                stops=sum(p["how"] == "stop" for p in old_pos_base),
                delists=sum(p["how"] == "delist" for p in old_pos_base),
            ),
            "FIXED_QTY_NL_BASE_SLIP0": dict(
                metrics=full_metrics(fq_base_0_net),
                tstats=fq_base_0_ts,
                mean_bps=round(float(np.mean(fq_base_0_unets) * 1e4), 1),
                median_bps=round(float(np.median(fq_base_0_unets) * 1e4), 1),
                hit_pct=round(float((np.asarray(fq_base_0_unets) > 0).mean() * 100.0), 1),
                stops=sum(p["how"] == "stop" for p in fq_base_0_pos),
                delists=sum(p["how"] == "delist" for p in fq_base_0_pos),
                delta_sharpe_vs_old=round(dsh_a0, 3),
                paired_p_vs_old=round(p_a0, 4),
            ),
            "FIXED_QTY_NL_BASE_SLIP15": dict(
                metrics=full_metrics(fq_base_15_net),
                tstats=fq_base_15_ts,
                mean_bps=round(float(np.mean(fq_base_15_unets) * 1e4), 1),
                median_bps=round(float(np.median(fq_base_15_unets) * 1e4), 1),
                hit_pct=round(float((np.asarray(fq_base_15_unets) > 0).mean() * 100.0), 1),
                stops=sum(p["how"] == "stop" for p in fq_base_15_pos),
                delists=sum(p["how"] == "delist" for p in fq_base_15_pos),
                delta_sharpe_vs_old=round(dsh_a15, 3),
                paired_p_vs_old=round(p_a15, 4),
            ),
        }

        # ---- (b) Fixed-Qty NL_TP50 (0, 15, 100, 300 bps stop slippage stress) ----
        old_tp50_net, _, _, _ = nqe.run_rule(K, KM, FDM, F, events, days, hedge_sym=hedge_sym, tp_drop=0.50)
        old_pos_tp50 = [nqe.simulate_position(KM[s], KM[hedge_sym], FDM.get(s, {}), FDM[hedge_sym], E, nqe.H_DAYS, nls.STOP, tp_drop=0.50) for s, _, E in events]
        old_tp50_unets = [nqe.unit_net(p, coin_tp_cost=nqe.MAKER_TP) for p in old_pos_tp50]

        tp50_stress = {
            "OLD_DAILY_RESET_NL_TP50": dict(
                metrics=full_metrics(old_tp50_net),
                mean_bps=round(float(np.mean(old_tp50_unets) * 1e4), 1),
                median_bps=round(float(np.median(old_tp50_unets) * 1e4), 1),
                hit_pct=round(float((np.asarray(old_tp50_unets) > 0).mean() * 100.0), 1),
                tp_fills=sum(p["how"] == "tp" for p in old_pos_tp50),
                stops=sum(p["how"] == "stop" for p in old_pos_tp50),
            )
        }
        fq_tp50_15_pos = None
        fq_tp50_15_net = None
        fq_tp50_15_unets = None
        for sbps in STOP_SLIP_STRESS_BPS:
            pos_tp = run_positions_fixed_qty(KM, FDM, events, hedge_sym, tp_drop=0.50, stop_slip=sbps / 1e4)
            net_m, _, ts_m = build_fixed_qty_book(pos_tp, days, coin_tp_cost=nqe.MAKER_TP)
            net_t, _, _ = build_fixed_qty_book(pos_tp, days, coin_tp_cost=nqe.COIN_SIDE)
            unets_m = [unit_net_fixed_qty(p, coin_tp_cost=nqe.MAKER_TP) for p in pos_tp]
            dsh_vs_old, p_vs_old = nqe.paired_month_block_p(net_m, old_tp50_net, reps=BOOT, seed=SEED)
            dsh_vs_fqb, p_vs_fqb = nqe.paired_month_block_p(net_m, fq_base_15_net, reps=BOOT, seed=SEED)
            key = f"FIXED_QTY_NL_TP50_SLIP{sbps}"
            tp50_stress[key] = dict(
                stop_slip_bps=sbps,
                total_stop_coin_cost_bps=15 + sbps,
                metrics=full_metrics(net_m),
                taker_tp_sharpe=full_metrics(net_t)["sharpe"],
                tstats=ts_m,
                mean_bps=round(float(np.mean(unets_m) * 1e4), 1),
                median_bps=round(float(np.median(unets_m) * 1e4), 1),
                hit_pct=round(float((np.asarray(unets_m) > 0).mean() * 100.0), 1),
                tp_fills=sum(p["how"] == "tp" for p in pos_tp),
                stops=sum(p["how"] == "stop" for p in pos_tp),
                delists=sum(p["how"] == "delist" for p in pos_tp),
                delta_sharpe_vs_old_tp50=round(dsh_vs_old, 3),
                paired_p_vs_old_tp50=round(p_vs_old, 4),
                delta_sharpe_vs_fq_base=round(dsh_vs_fqb, 3),
                paired_p_vs_fq_base=round(p_vs_fqb, 4),
            )
            if sbps == 15:
                fq_tp50_15_pos = pos_tp
                fq_tp50_15_net = net_m
                fq_tp50_15_unets = unets_m

        sec_b[hedge_sym] = tp50_stress

        # ---- (c) Fixed-Qty NL_TP50 + DAILY_VT20 vs ENTRY_VT20 (exact rebalance costs) ----
        vol20_fq = fq_tp50_15_net.rolling(20, min_periods=10).std().shift(1) * np.sqrt(365.0)
        dscale_vt20 = (0.20 / vol20_fq).clip(0.25, 1.0).fillna(1.0)
        em_vt20 = [
            float(np.clip(0.20 / vol20_fq.get(E, np.nan), 0.25, 1.0))
            if (np.isfinite(vol20_fq.get(E, np.nan)) and vol20_fq.get(E, np.nan) > 0)
            else 1.0
            for E in entry_dates
        ]
        em_vt20_ivol = [
            max(0.20, m_vt * float(np.clip(0.08 / sig, 0.30, 1.0)))
            for m_vt, sig in zip(em_vt20, pre_sigs)
        ]

        net_dvt20, w_dvt20, ts_dvt20 = build_fixed_qty_book(fq_tp50_15_pos, days, daily_scale=dscale_vt20, cost_mult=1.0)
        net_dvt20_c2, _, _ = build_fixed_qty_book(fq_tp50_15_pos, days, daily_scale=dscale_vt20, cost_mult=2.0)

        net_evt20, w_evt20, ts_evt20 = build_fixed_qty_book(fq_tp50_15_pos, days, entry_mults=em_vt20, cost_mult=1.0)
        net_evt20_c2, _, _ = build_fixed_qty_book(fq_tp50_15_pos, days, entry_mults=em_vt20, cost_mult=2.0)

        net_eivol, w_eivol, ts_eivol = build_fixed_qty_book(fq_tp50_15_pos, days, entry_mults=em_vt20_ivol, cost_mult=1.0)
        net_eivol_c2, _, _ = build_fixed_qty_book(fq_tp50_15_pos, days, entry_mults=em_vt20_ivol, cost_mult=2.0)

        # Also run Old Daily-Reset DAILY_VT20 & ENTRY_VT20 on same hedge for apples-to-apples comparison
        old_dd_nets, old_dd_c2, old_dd_ts, _ = ndc.eval_hedge_suite(K, KM, FDM, events, days, hedge_sym)

        sec_c[hedge_sym] = {}
        for tag, s_net, s_c2, s_ts in (
            ("FIXED_QTY_NL_TP50_BASE", fq_tp50_15_net, build_fixed_qty_book(fq_tp50_15_pos, days, cost_mult=2.0)[0], tp50_stress["FIXED_QTY_NL_TP50_SLIP15"]["tstats"]),
            ("FIXED_QTY_DAILY_VT20", net_dvt20, net_dvt20_c2, ts_dvt20),
            ("FIXED_QTY_ENTRY_VT20", net_evt20, net_evt20_c2, ts_evt20),
            ("FIXED_QTY_ENTRY_VT20_IVOL", net_eivol, net_eivol_c2, ts_eivol),
        ):
            dsh_tp, p_tp = nqe.paired_month_block_p(s_net, fq_tp50_15_net, reps=BOOT, seed=SEED)
            dsh_dv, p_dv = nqe.paired_month_block_p(s_net, net_dvt20, reps=BOOT, seed=SEED)
            sec_c[hedge_sym][tag] = dict(
                metrics=full_metrics(s_net),
                cost2x_sharpe=full_metrics(s_c2)["sharpe"],
                tstats=s_ts,
                delta_sharpe_vs_tp50=round(dsh_tp, 3),
                paired_p_vs_tp50=round(p_tp, 4),
                delta_sharpe_vs_daily_vt20=round(dsh_dv, 3),
                paired_p_vs_daily_vt20=round(p_dv, 4),
            )
        sec_c[hedge_sym]["OLD_DAILY_RESET_DAILY_VT20"] = dict(
            metrics=full_metrics(old_dd_nets["NL_DAILY_VT20"]),
            cost2x_sharpe=full_metrics(old_dd_c2["NL_DAILY_VT20"])["sharpe"],
            tstats=old_dd_ts["NL_DAILY_VT20"],
        )
        sec_c[hedge_sym]["OLD_DAILY_RESET_ENTRY_VT20"] = dict(
            metrics=full_metrics(old_dd_nets["NL_ENTRY_VT20"]),
            cost2x_sharpe=full_metrics(old_dd_c2["NL_ENTRY_VT20"])["sharpe"],
            tstats=old_dd_ts["NL_ENTRY_VT20"],
        )

        # ---- (d) Realistic Small-Account Delta-MIN_NOTIONAL Feasibility Audit ($200, $1,000, $5,000) ----
        min_h = MIN_NOTIONAL_HEDGE[hedge_sym]
        hedge_audit = {}
        for rule_name, w_targ in (("DAILY_VT20", w_dvt20), ("ENTRY_VT20", w_evt20)):
            rule_res = {}
            for eq in ACCOUNT_SIZES:
                eq_key = f"${int(eq)}"
                eq_res = {}
                for mode in ("coin5_batched_hedge", "paired_slot", "coin5_only"):
                    w_exec, fstats = simulate_min_notional_execution(
                        fq_tp50_15_pos, w_targ, eq=eq,
                        min_coin=MIN_NOTIONAL_COIN, min_hedge=min_h, mode=mode,
                    )
                    net_mn, _, ts_mn = build_fixed_qty_book(fq_tp50_15_pos, days, w_override=w_exec)
                    eq_res[mode] = dict(
                        filter_stats=fstats,
                        metrics=full_metrics(net_mn),
                        tstats=ts_mn,
                    )
                rule_res[eq_key] = eq_res
            hedge_audit[rule_name] = rule_res
        sec_d[hedge_sym] = hedge_audit

        # ---- (e) Year-by-year (2022..2026) Fixed-Qty NL_BASE & NL_TP50 ----
        sec_e[hedge_sym] = {
            "FIXED_QTY_NL_BASE_SLIP15": year_by_year_table(fq_base_15_pos, events, fq_base_15_net, fq_base_15_unets),
            "FIXED_QTY_NL_BASE_SLIP0": year_by_year_table(fq_base_0_pos, events, fq_base_0_net, fq_base_0_unets),
            "FIXED_QTY_NL_TP50_SLIP15": year_by_year_table(fq_tp50_15_pos, events, fq_tp50_15_net, fq_tp50_15_unets),
            "OLD_DAILY_RESET_NL_BASE": year_by_year_table(old_pos_base, events, old_base_net, old_base_unets),
            "OLD_DAILY_RESET_NL_TP50": year_by_year_table(old_pos_tp50, events, old_tp50_net, old_tp50_unets),
        }

    return dict(
        meta=dict(
            events=len(events),
            window=f"{rc.SEL0.date()} -> {rc.END.date()}",
            parity_old_base_err=parity_base_err,
            parity_old_tp50_err=parity_tp50_err,
            constants=dict(
                slot=nqe.SLOT,
                stop=nls.STOP,
                coin_side_bps=round(nqe.COIN_SIDE * 1e4, 1),
                hedge_side_bps=round(nqe.HEDGE_SIDE * 1e4, 1),
                maker_tp_bps=round(nqe.MAKER_TP * 1e4, 1),
                delist_pen_bps=round(nqe.DELIST_PEN * 1e4, 1),
                intraday_fund_frac=0.5,
                min_notional_coin=MIN_NOTIONAL_COIN,
                min_notional_hedge=MIN_NOTIONAL_HEDGE,
            ),
        ),
        sec_a_base_comparison=sec_a,
        sec_b_tp50_stop_slip_stress=sec_b,
        sec_c_dd_control_fixed_qty=sec_c,
        sec_d_min_notional_audit=sec_d,
        sec_e_year_by_year=sec_e,
    )


def format_markdown(res: dict) -> str:
    meta = res["meta"]
    lines = [
        "# Pillar 1B: `NL_D10_H28` True Fixed-Qty & Delta-`MIN_NOTIONAL` Reality Audit",
        "",
        f"- **Window & Sample:** `{meta['window']}` (`{meta['events']}` eligible events)",
        f"- **Parity Check vs Existing Daily-Reset Baselines:** `NL_BASE` max err `{meta['parity_old_base_err']:.2e}`, `NL_TP50` max err `{meta['parity_old_tp50_err']:.2e}`",
        "- **Simulator Accounting Fixes:**",
        "  1. Fixed contract quantities at entry (`q_c = -1/entry_c`, `q_h = +1/entry_h`), **no daily notional reset**.",
        "  2. Funding charged/received on current mark notional `+(pc/entry_c)*fr_c - (pb/entry_h)*fr_h`, prorated `0.5x` on intraday stop/TP exit days.",
        "  3. Exit fees proportional to actual exit notional ratios (`px/entry_c`, `cb/entry_h`) instead of `1.0`.",
        "  4. Stop slippage (`15 / 100 / 300 bps`) charged on stop-exit notional (`COIN_SIDE + stop_slip`); `0 bps` extra also reported to isolate pure fixed-qty math.",
        "",
        "## (a) Fixed-Qty `NL_BASE` vs Old Daily-Reset `NL_BASE` (BTC / ETH / SOL)",
        "",
        "| Hedge | Variant | Sharpe | ΔSh vs Old (`p`) | Tot % | CAGR | MaxDD | Ulcer | Mean bp | Med bp | Hit % | Stops / Del |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for h in HEDGES:
        sa = res["sec_a_base_comparison"][h]
        for vname, label in (
            ("OLD_DAILY_RESET_NL_BASE", "Old Daily-Reset `NL_BASE`"),
            ("FIXED_QTY_NL_BASE_SLIP0", "Fixed-Qty `NL_BASE` (0bp extra stop slip)"),
            ("FIXED_QTY_NL_BASE_SLIP15", "Fixed-Qty `NL_BASE` (15bp stop slip)"),
        ):
            r = sa[vname]
            m = r["metrics"]
            dcol = "—" if "delta_sharpe_vs_old" not in r else f"`{r['delta_sharpe_vs_old']:+.3f} ({r['paired_p_vs_old']:.3f})`"
            lines.append(
                f"| `{h}` | {label} | **{m['sharpe']:.2f}** | {dcol} | `{m['tot_pct']:+.1f}%` | `{m['cagr_pct']:+.1f}%` | `{m['dd_pct']:.1f}%` | `{m['ulcer']:.2f}` | `{r['mean_bps']:+.1f}` | `{r['median_bps']:+.1f}` | `{r['hit_pct']:.1f}%` | `{r['stops']} / {r['delists']}` |"
            )

    lines += [
        "",
        "## (b) Fixed-Qty `NL_TP50` Stop-Slippage Stress (`15 / 100 / 300 bps`) vs Old Daily-Reset `NL_TP50`",
        "",
        "| Hedge | Variant | Stop Cost (Extra+15bp) | Sharpe | Taker-TP Sh | ΔSh vs FQ-Base (`p`) | Tot % | CAGR | MaxDD | Ulcer | h1 / h2 / test | Mean / Med bp | TP / Stop |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|---|",
    ]
    for h in HEDGES:
        sb = res["sec_b_tp50_stop_slip_stress"][h]
        ro = sb["OLD_DAILY_RESET_NL_TP50"]
        mo = ro["metrics"]
        lines.append(
            f"| `{h}` | Old Daily-Reset `NL_TP50` | `15 bp` | **{mo['sharpe']:.2f}** | — | — | `{mo['tot_pct']:+.1f}%` | `{mo['cagr_pct']:+.1f}%` | `{mo['dd_pct']:.1f}%` | `{mo['ulcer']:.2f}` | `{mo['h1']:.2f} / {mo['h2']:.2f} / {mo['test']:.2f}` | `{ro['mean_bps']:+.0f} / {ro['median_bps']:+.0f}` | `{ro['tp_fills']} / {ro['stops']}` |"
        )
        for sbps in STOP_SLIP_STRESS_BPS:
            r = sb[f"FIXED_QTY_NL_TP50_SLIP{sbps}"]
            m = r["metrics"]
            lines.append(
                f"| `{h}` | Fixed-Qty `NL_TP50` (`{sbps}bp` slip) | `{sbps}bp ({r['total_stop_coin_cost_bps']}bp tot)` | **{m['sharpe']:.2f}** | `{r['taker_tp_sharpe']:.2f}` | `{r['delta_sharpe_vs_fq_base']:+.3f} ({r['paired_p_vs_fq_base']:.3f})` | `{m['tot_pct']:+.1f}%` | `{m['cagr_pct']:+.1f}%` | `{m['dd_pct']:.1f}%` | `{m['ulcer']:.2f}` | `{m['h1']:.2f} / {m['h2']:.2f} / {m['test']:.2f}` | `{r['mean_bps']:+.0f} / {r['median_bps']:+.0f}` | `{r['tp_fills']} / {r['stops']}` |"
            )

    lines += [
        "",
        "## (c) Fixed-Qty `NL_TP50 + DAILY_VT20` vs `NL_TP50 + ENTRY_VT20` (Exact Mark Rebalance Costs)",
        "",
        "| Hedge | Variant | Sharpe | `2×` Cost Sh | ΔSh vs FQ-TP50 (`p`) | ΔSh vs FQ-DVT20 (`p`) | CAGR | MaxDD | Ulcer | Calmar | h1 / h2 / test | Ciro/yr | Cost % |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for h in HEDGES:
        sc = res["sec_c_dd_control_fixed_qty"][h]
        for key, label in (
            ("FIXED_QTY_NL_TP50_BASE", "FQ `NL_TP50` (Unscaled)"),
            ("FIXED_QTY_DAILY_VT20", "FQ `NL_TP50 + DAILY_VT20`"),
            ("FIXED_QTY_ENTRY_VT20", "FQ `NL_TP50 + ENTRY_VT20`"),
            ("FIXED_QTY_ENTRY_VT20_IVOL", "FQ `NL_TP50 + ENTRY_VT20_IVOL`"),
            ("OLD_DAILY_RESET_DAILY_VT20", "Old Daily-Reset `DAILY_VT20`"),
            ("OLD_DAILY_RESET_ENTRY_VT20", "Old Daily-Reset `ENTRY_VT20`"),
        ):
            r = sc[key]
            m = r["metrics"]
            c2 = f"`{r['cost2x_sharpe']:.2f}`" if "cost2x_sharpe" in r else "—"
            d1 = f"`{r['delta_sharpe_vs_tp50']:+.3f} ({r['paired_p_vs_tp50']:.3f})`" if "delta_sharpe_vs_tp50" in r else "—"
            d2 = f"`{r['delta_sharpe_vs_daily_vt20']:+.3f} ({r['paired_p_vs_daily_vt20']:.3f})`" if "delta_sharpe_vs_daily_vt20" in r else "—"
            ts = r["tstats"]
            lines.append(
                f"| `{h}` | {label} | **{m['sharpe']:.2f}** | {c2} | {d1} | {d2} | `{m['cagr_pct']:+.1f}%` | `{m['dd_pct']:.1f}%` | `{m['ulcer']:.2f}` | `{m['calmar']:.2f}` | `{m['h1']:.2f} / {m['h2']:.2f} / {m['test']:.2f}` | `{ts['ann_turnover']:.1f}×` | `{ts['total_cost_pct']:.1f}%` |"
            )

    lines += [
        "",
        "## (d) Realistic Small-Account Delta-`MIN_NOTIONAL` Feasibility Audit (`$200`, `$1,000`, `$5,000`)",
        "",
        "Binance Futures minimums: `$5` coin (`*USDT`), `$50` `BTCUSDT`, `$20` `ETHUSDT`, `$5` `SOLUSDT`. Full exits (`reduceOnly`) always execute.",
        "",
        "### Target Rebalance Attrition & Batched-Hedge Execution (`coin5_batched_hedge`: `$5` coin + net hedge `>= min_hedge`)",
        "",
        "| Hedge (Min) | Equity | Rule | Target Rebal N | `< $5` Coin % | `< MinH` Slot % | Net-H `< MinH` % | Entry Blk % | Rebal Drop % | Sharpe | CAGR | MaxDD | Ulcer | h1 / h2 / test |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for h in HEDGES:
        min_h = int(MIN_NOTIONAL_HEDGE[h])
        for eq in ACCOUNT_SIZES:
            eq_key = f"${int(eq)}"
            for rule_name in ("DAILY_VT20", "ENTRY_VT20"):
                cell = res["sec_d_min_notional_audit"][h][rule_name][eq_key]["coin5_batched_hedge"]
                fs = cell["filter_stats"]
                m = cell["metrics"]
                lines.append(
                    f"| `{h}` (`${min_h}`) | `{eq_key}` | `{rule_name}` | `{fs['ideal_rebal_orders']}` | `{fs['ideal_rebal_lt_coin_pct']:.1f}%` | `{fs['ideal_rebal_lt_hedge_pct']:.1f}%` | `{fs['ideal_net_hedge_rebal_lt_pct']:.1f}%` | `{fs['entries_blocked_pct']:.1f}%` | `{fs['rebal_dropped_pct']:.1f}%` | **{m['sharpe']:.2f}** | `{m['cagr_pct']:+.1f}%` | `{m['dd_pct']:.1f}%` | `{m['ulcer']:.2f}` | `{m['h1']:.2f} / {m['h2']:.2f} / {m['test']:.2f}` |"
                )

    lines += [
        "",
        "### Strict Paired-Slot (`max($5, min_hedge)` per leg) vs Coin-Only (`$5` coin) Comparison",
        "",
        "| Hedge | Equity | Rule | Paired Entry Blk % | Paired Rebal Drop % | Paired Sh / DD | Coin-Only Rebal Drop % | Coin-Only Sh / DD |",
        "|---|---|---|---:|---:|---|---:|---|",
    ]
    for h in HEDGES:
        for eq in ACCOUNT_SIZES:
            eq_key = f"${int(eq)}"
            for rule_name in ("DAILY_VT20", "ENTRY_VT20"):
                ps = res["sec_d_min_notional_audit"][h][rule_name][eq_key]["paired_slot"]
                co = res["sec_d_min_notional_audit"][h][rule_name][eq_key]["coin5_only"]
                lines.append(
                    f"| `{h}` | `{eq_key}` | `{rule_name}` | `{ps['filter_stats']['entries_blocked_pct']:.1f}%` | `{ps['filter_stats']['rebal_dropped_pct']:.1f}%` | **{ps['metrics']['sharpe']:.2f}** / `{ps['metrics']['dd_pct']:.1f}%` | `{co['filter_stats']['rebal_dropped_pct']:.1f}%` | **{co['metrics']['sharpe']:.2f}** / `{co['metrics']['dd_pct']:.1f}%` |"
                )

    lines += [
        "",
        "## (e) Year-by-Year (`2022..2026`) Fixed-Qty `NL_BASE` & `NL_TP50` (`BTCUSDT` Hedge)",
        "",
        "| Year | Events | FQ `NL_BASE` Mean / Med bp | FQ `NL_BASE` Sh / DD | FQ `NL_TP50` Mean / Med bp | FQ `NL_TP50` Sh / DD | Old `NL_TP50` Mean / Med bp | Old `NL_TP50` Sh / DD |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    ye_btc = res["sec_e_year_by_year"]["BTCUSDT"]
    for yr in ("2022", "2023", "2024", "2025", "2026"):
        b = ye_btc["FIXED_QTY_NL_BASE_SLIP15"][yr]
        t = ye_btc["FIXED_QTY_NL_TP50_SLIP15"][yr]
        o = ye_btc["OLD_DAILY_RESET_NL_TP50"][yr]
        lines.append(
            f"| `{yr}` | `{b['events']}` | `{b['mean_bps']:+.1f} / {b['median_bps']:+.1f}` | **{b['sharpe']:.2f}** / `{b['dd_pct']:.1f}%` | `{t['mean_bps']:+.1f} / {t['median_bps']:+.1f}` | **{t['sharpe']:.2f}** / `{t['dd_pct']:.1f}%` | `{o['mean_bps']:+.1f} / {o['median_bps']:+.1f}` | `{o['sharpe']:.2f}` / `{o['dd_pct']:.1f}%` |"
        )

    lines += [
        "",
        "### Year-by-Year (`2022..2026`) Fixed-Qty `NL_BASE` & `NL_TP50` on `ETHUSDT` & `SOLUSDT` Hedges",
        "",
        "| Hedge | Year | Events | FQ `NL_BASE` Mean / Med bp | FQ `NL_BASE` Sh / DD | FQ `NL_TP50` Mean / Med bp | FQ `NL_TP50` Sh / DD |",
        "|---|---|---:|---|---|---|---|",
    ]
    for h in ("ETHUSDT", "SOLUSDT"):
        yh = res["sec_e_year_by_year"][h]
        for yr in ("2022", "2023", "2024", "2025", "2026"):
            b = yh["FIXED_QTY_NL_BASE_SLIP15"][yr]
            t = yh["FIXED_QTY_NL_TP50_SLIP15"][yr]
            lines.append(
                f"| `{h}` | `{yr}` | `{b['events']}` | `{b['mean_bps']:+.1f} / {b['median_bps']:+.1f}` | **{b['sharpe']:.2f}** / `{b['dd_pct']:.1f}%` | `{t['mean_bps']:+.1f} / {t['median_bps']:+.1f}` | **{t['sharpe']:.2f}** / `{t['dd_pct']:.1f}%` |"
            )

    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    res = run_audit()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "nl_fixed_qty_audit.json"
    md_path = args.out_dir / "nl_fixed_qty_audit.md"
    json_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md_path.write_text(format_markdown(res), encoding="utf-8")

    summary = {
        "events": res["meta"]["events"],
        "btc_base_old_sh": res["sec_a_base_comparison"]["BTCUSDT"]["OLD_DAILY_RESET_NL_BASE"]["metrics"]["sharpe"],
        "btc_base_fq_slip15_sh": res["sec_a_base_comparison"]["BTCUSDT"]["FIXED_QTY_NL_BASE_SLIP15"]["metrics"]["sharpe"],
        "btc_tp50_old_sh": res["sec_b_tp50_stop_slip_stress"]["BTCUSDT"]["OLD_DAILY_RESET_NL_TP50"]["metrics"]["sharpe"],
        "btc_tp50_fq_slip15_sh": res["sec_b_tp50_stop_slip_stress"]["BTCUSDT"]["FIXED_QTY_NL_TP50_SLIP15"]["metrics"]["sharpe"],
        "btc_tp50_fq_slip300_sh": res["sec_b_tp50_stop_slip_stress"]["BTCUSDT"]["FIXED_QTY_NL_TP50_SLIP300"]["metrics"]["sharpe"],
        "btc_fq_daily_vt20_sh": res["sec_c_dd_control_fixed_qty"]["BTCUSDT"]["FIXED_QTY_DAILY_VT20"]["metrics"]["sharpe"],
        "btc_fq_entry_vt20_sh": res["sec_c_dd_control_fixed_qty"]["BTCUSDT"]["FIXED_QTY_ENTRY_VT20"]["metrics"]["sharpe"],
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
