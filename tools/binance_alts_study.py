"""Single-exchange (Binance USD-M) altcoin study:
Family 1: Weekly Cross-Sectional Momentum (XSM_7D_K4, XSM_14D_K4, XSM_7_21_K4).
Family 2: Extreme Negative Funding Squeeze + BTC Beta Hedge (ENF_3BP_H3, ENF_5BP_H3).

Pre-registered plan: analysis/reports/binance_single_venue_20261122/PLAN_binance_alts.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/binance_single_venue_20261122/PLAN_binance_alts.md"
OUT = ROOT / "analysis/reports/binance_single_venue_20261122"
SNAPS = (
    ROOT / "data/snapshots/xcoinsS_20261016",
    ROOT / "data/snapshots/xcoins14_20261015",
    ROOT / "data/snapshots/xcoinsC_20261015",
    ROOT / "data/snapshots/xcoinsU_20261015",
    ROOT / "data/snapshots/xcoins_20261013",
)
REF_SNAP = ROOT / "data/snapshots/refresh_20261014"

TAKER_SIDE = rc.COST_PROFILES["REAL_USDT_BNB"]["taker_side"]  # 5 bps / side
DELIST_PENALTY = 0.01  # 100 bps penalty if an open position's coin stops having data
MIN_MED_VOL_USD = 10_000_000.0  # $10M trailing 30d median daily quote volume
SEED = 20261122


def _utc_idx(ts_series):
    return pd.to_datetime(ts_series, utc=True)


def load_coin_panel():
    """Load all unique local Binance altcoins (longest kline coverage per coin) + BTC/ETH/SOL.

    Returns daily (00:00 UTC) DataFrames: close, daily_qvol, daily_fund (sum of funding over (d-1, d]),
    and funding_24h_mean (mean of funding settlements in (d-1, d]) + funding_24h_count.
    """
    best_paths = {}
    for sn in SNAPS:
        if not sn.exists():
            continue
        for kp in sn.glob("*USDT_klines_1h.parquet"):
            sym = kp.name.replace("USDT_klines_1h.parquet", "")
            fp = sn / f"{sym}USDT_funding.parquet"
            if not fp.exists():
                continue
            size = kp.stat().st_size
            if sym not in best_paths or size > best_paths[sym][0]:
                best_paths[sym] = (size, kp, fp)

    days = pd.date_range("2021-12-01", "2026-10-14", freq="D", tz="UTC")
    closes, qvols, fund_sum, fund_mean, fund_cnt = {}, {}, {}, {}, {}

    def _load_one(sym, kp, fp):
        k = pd.read_parquet(kp)
        cols = {c.lower(): c for c in k.columns}
        tc = cols["timestamp"]
        cc_col = cols["close"]
        qc = cols.get("quote_volume") or cols.get("quote_asset_volume")
        vc = cols.get("volume")
        t_close = _utc_idx(k[tc]) + pd.Timedelta(hours=1)
        c_ser = pd.Series(pd.to_numeric(k[cc_col], errors="coerce").to_numpy(), index=t_close).dropna().sort_index()
        c_ser = c_ser[~c_ser.index.duplicated(keep="last")]
        # Daily close at 00:00 UTC (known at 00:00 UTC from 23:00-00:00 bar)
        c_d = c_ser[c_ser.index.hour == 0].reindex(days)

        if qc:
            qv_h = pd.Series(pd.to_numeric(k[qc], errors="coerce").to_numpy(), index=t_close).sort_index()
        else:
            qv_h = pd.Series(pd.to_numeric(k[vc], errors="coerce").to_numpy() * pd.to_numeric(k[cc_col], errors="coerce").to_numpy(), index=t_close).sort_index()
        qv_h = qv_h[~qv_h.index.duplicated(keep="last")]
        # Daily quote volume over (d-1 00:00, d 00:00] attributed to d 00:00 (strictly known at d 00:00!)
        # Shift by -1s so 00:00 belongs to the day just ending, then floor + 1D = d 00:00
        day_end = (qv_h.index - pd.Timedelta(seconds=1)).floor("D") + pd.Timedelta(days=1)
        qv_d = qv_h.groupby(day_end).sum().reindex(days)

        # Funding over (d-1 00:00, d 00:00] attributed to d 00:00 (known at d 00:00)
        f = pd.read_parquet(fp)
        ftc = next(c for c in f.columns if "time" in c.lower())
        frc = next(c for c in f.columns if "rate" in c.lower())
        ft = _utc_idx(f[ftc])
        fr = pd.Series(pd.to_numeric(f[frc], errors="coerce").to_numpy(), index=ft).dropna().sort_index()
        fr = fr[~fr.index.duplicated(keep="last")]
        f_day_end = (fr.index - pd.Timedelta(seconds=1)).floor("D") + pd.Timedelta(days=1)
        fs_d = fr.groupby(f_day_end).sum().reindex(days).fillna(0.0)
        fm_d = fr.groupby(f_day_end).mean().reindex(days)
        fc_d = fr.groupby(f_day_end).count().reindex(days).fillna(0.0)
        return c_d, qv_d, fs_d, fm_d, fc_d

    for sym, (_, kp, fp) in sorted(best_paths.items()):
        c_d, qv_d, fs_d, fm_d, fc_d = _load_one(sym, kp, fp)
        closes[sym] = c_d
        qvols[sym] = qv_d
        fund_sum[sym] = fs_d
        fund_mean[sym] = fm_d
        fund_cnt[sym] = fc_d

    ref_closes, ref_fsum = {}, {}
    for sym in ("BTC", "ETH", "SOL"):
        kp = REF_SNAP / f"historical/{sym}USDT_1h.parquet"
        fp = next(REF_SNAP.rglob(f"*{sym}*fund*.parquet"))
        c_d, _, fs_d, _, _ = _load_one(sym, kp, fp)
        ref_closes[sym] = c_d
        ref_fsum[sym] = fs_d

    return {
        "days": days,
        "close": pd.DataFrame(closes, index=days),
        "qvol": pd.DataFrame(qvols, index=days),
        "fund_sum": pd.DataFrame(fund_sum, index=days),
        "fund_mean": pd.DataFrame(fund_mean, index=days),
        "fund_cnt": pd.DataFrame(fund_cnt, index=days),
        "ref_close": pd.DataFrame(ref_closes, index=days),
        "ref_fund_sum": pd.DataFrame(ref_fsum, index=days),
    }


def eligible_mask(close_df, qvol_df, min_vol=MIN_MED_VOL_USD, min_days=30):
    """Causal eligibility mask at each day d 00:00 UTC using ONLY data <= d."""
    has_hist = close_df.notna().rolling(min_days, min_periods=min_days).sum() >= min_days
    med_vol = qvol_df.rolling(min_days, min_periods=20).median()
    return close_df.notna() & has_hist & (med_vol >= min_vol)


def bh_adjust(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    q = {}
    prev = 1.0
    for i in range(m - 1, -1, -1):
        name, p = items[i]
        val = min(prev, p * m / (i + 1))
        q[name] = float(val)
        prev = val
    return q


def block_bootstrap_p(series, block_len=14, reps=2000, seed=SEED):
    """One-sided circular block bootstrap P(Sharpe <= 0) and 90% CI for annualized Sharpe."""
    x = pd.Series(series).dropna().to_numpy(float)
    n = len(x)
    if n < 30 or np.std(x) == 0:
        return {"p_le_0": 1.0, "ci90": [float("nan"), float("nan")]}
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_len)
    sh = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block_len)) % n for s in starts])[:n]
        samp = x[idx]
        sd = samp.std(ddof=1)
        sh[i] = (samp.mean() / sd * math.sqrt(365)) if sd > 0 else 0.0
    return {
        "p_le_0": round(float(np.mean(sh <= 0.0)), 4),
        "ci90": [round(float(np.quantile(sh, 0.05)), 2), round(float(np.quantile(sh, 0.95)), 2)],
    }


def regularity_stats(series):
    """Regularity / smoothness metrics: positive months %, longest underwater days, Sharpe ex-best-5/20."""
    s = pd.Series(series).dropna()
    if s.empty:
        return {}
    eq = (1.0 + s).cumprod()
    peak = np.maximum.accumulate(np.r_[1.0, eq.to_numpy()])[1:]
    uw = eq.to_numpy() < peak
    max_uw = cur = 0
    for flag in uw:
        if flag:
            cur += 1
            max_uw = max(max_uw, cur)
        else:
            cur = 0
    idx = s.index.tz_convert(None) if s.index.tz is not None else s.index
    mon = pd.Series(s.to_numpy(), index=idx).groupby(idx.to_period("M")).apply(lambda r: (1.0 + r).prod() - 1.0)
    nz = s[s != 0]
    s_ex5 = s.drop(s.nlargest(5).index) if len(s) > 30 else s
    s_ex20 = s.drop(s.nlargest(20).index) if len(s) > 45 else s
    return {
        "months": int(len(mon)),
        "pos_months": int((mon > 0).sum()),
        "pos_months_pct": round(float((mon > 0).mean() * 100), 1),
        "worst_month_pct": round(float(mon.min() * 100), 2),
        "best_month_pct": round(float(mon.max() * 100), 2),
        "max_underwater_days": int(max_uw),
        "skew": round(float(s.skew()), 2),
        "active_days_pct": round(float((s != 0).mean() * 100), 1),
        "day_hit_pct": round(float((nz > 0).mean() * 100), 1) if len(nz) else None,
        "sharpe_ex_best5": round(rc.sharpe(s_ex5), 2),
        "sharpe_ex_best20": round(rc.sharpe(s_ex20), 2),
    }


def simulate_xs_weights(close_df, fund_sum_df, target_w, taker_side=TAKER_SIDE, delist_penalty=DELIST_PENALTY):
    """Simulate daily portfolio returns from daily target weights (known at d 00:00, held over (d, d+1]).

    Returns (net_series, price_series, fund_series, cost_series, turnover_series).
    """
    # Daily return from d 00:00 to d+1 00:00, indexed by d+1 (accrual day)
    ret_1d = close_df.pct_change(fill_method=None)
    # Held weight over (d, d+1] is target_w at d, shifted by 1 to align with d+1 accrual
    held = target_w.shift(1).fillna(0.0)
    # Delist / missing-next-close handling: if held != 0 on day d+1 and ret_1d is NaN, apply delist_penalty
    missing_exit = (held != 0.0) & ret_1d.isna()
    safe_ret = ret_1d.fillna(0.0)
    price_pnl = (held * safe_ret).sum(axis=1) - (held.abs() * missing_exit.astype(float) * delist_penalty).sum(axis=1)
    # Funding: long pays +f, short receives +f -> pnl = -held * fund_sum
    fund_pnl = (-held * fund_sum_df.reindex_like(held).fillna(0.0)).sum(axis=1)
    # Turnover at d 00:00 attributed to d+1 (matching coin_book convention)
    # Also zero out coins that disappeared so they aren't double-counted
    turn = target_w.diff().abs().fillna(target_w.abs()).sum(axis=1).shift(1).fillna(0.0)
    cost = turn * taker_side
    net = price_pnl + fund_pnl - cost
    return net, price_pnl, fund_pnl, cost, turn


def build_xs_momentum_weights(close_df, elig_df, mode, k=4, rebal_weekday=6):
    """Build weekly rebalanced (default Sunday=6 00:00 UTC) risk-adjusted momentum weights.

    Modes:
      - '7D': r_7 / sigma_30
      - '14D': r_14 / sigma_30
      - '7_21': 0.5 * cs_z(r_7/sigma_30) + 0.5 * cs_z(r_21/sigma_30)
    Strictly causal: at day d 00:00 uses closes <= d.
    """
    r1 = close_df.pct_change(fill_method=None)
    sig30 = r1.rolling(30, min_periods=20).std()
    r7 = close_df.pct_change(7, fill_method=None) / sig30
    r14 = close_df.pct_change(14, fill_method=None) / sig30
    r21 = close_df.pct_change(21, fill_method=None) / sig30

    def cs_z(df):
        m = df.mean(axis=1)
        s = df.std(axis=1).replace(0, np.nan)
        return df.sub(m, axis=0).div(s, axis=0)

    if mode == "7D":
        score = r7
    elif mode == "14D":
        score = r14
    elif mode == "7_21":
        score = 0.5 * cs_z(r7.where(elig_df)) + 0.5 * cs_z(r21.where(elig_df))
    else:
        raise ValueError(mode)

    score = score.where(elig_df & np.isfinite(score))
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    cur = pd.Series(0.0, index=close_df.columns)
    min_universe = 2 * k + 4
    for d in close_df.index:
        if d.weekday() == rebal_weekday:
            row = score.loc[d].dropna()
            if len(row) >= min_universe:
                top = row.nlargest(k).index
                bot = row.nsmallest(k).index
                cur = pd.Series(0.0, index=close_df.columns)
                cur.loc[top] = 1.0 / (2.0 * k)
                cur.loc[bot] = -1.0 / (2.0 * k)
            else:
                cur = pd.Series(0.0, index=close_df.columns)
        else:
            # Drop any coin whose data vanished mid-week
            gone = close_df.loc[d].isna()
            if (cur[gone] != 0).any():
                cur = cur.copy()
                cur[gone] = 0.0
        w.loc[d] = cur
    return w


def run_xs_random_control(close_df, fund_sum_df, elig_df, k=4, rebal_weekday=6, reps=500, seed=SEED):
    """Same weekly schedule, same K, random coin selection among eligible coins."""
    rng = np.random.default_rng(seed)
    days = close_df.index
    rebal_days = [d for d in days if d.weekday() == rebal_weekday]
    elig_lists = {d: elig_df.columns[elig_df.loc[d]].tolist() for d in rebal_days}
    min_u = 2 * k + 4
    mask = (days >= rc.SEL0) & (days < rc.END)
    ret_1d = close_df.pct_change(fill_method=None).fillna(0.0).to_numpy()
    fsum = fund_sum_df.fillna(0.0).to_numpy()
    col_idx = {c: i for i, c in enumerate(close_df.columns)}
    elig_idx = {d: np.array([col_idx[c] for c in cs], dtype=int) for d, cs in elig_lists.items() if len(cs) >= min_u}
    n_days, n_cols = close_df.shape
    day_to_i = {d: i for i, d in enumerate(days)}
    rebal_set = set(rebal_days)

    sh = np.empty(reps)
    for r in range(reps):
        W = np.zeros((n_days, n_cols), dtype=float)
        cur = np.zeros(n_cols, dtype=float)
        for i, d in enumerate(days):
            if d in rebal_set:
                cur = np.zeros(n_cols, dtype=float)
                arr = elig_idx.get(d)
                if arr is not None:
                    pick = rng.choice(arr, size=2 * k, replace=False)
                    cur[pick[:k]] = 1.0 / (2.0 * k)
                    cur[pick[k:]] = -1.0 / (2.0 * k)
            W[i] = cur
        held = np.vstack([np.zeros((1, n_cols)), W[:-1]])
        turn = np.vstack([np.abs(W[0:1]), np.abs(np.diff(W, axis=0))])
        turn_acc = np.vstack([np.zeros((1, n_cols)), turn[:-1]]).sum(axis=1)
        net = (held * ret_1d).sum(axis=1) - (held * fsum).sum(axis=1) - turn_acc * TAKER_SIDE
        x = net[mask]
        sd = x.std(ddof=1)
        sh[r] = (x.mean() / sd * math.sqrt(365)) if sd > 0 else 0.0
    return sh


def run_extreme_neg_funding(panel, elig_df, thr=-0.0003, hold_days=3, hedge_sym="BTC", naked=False, taker_side=TAKER_SIDE, n_null=2000, seed=SEED):
    """Family 2: Extreme negative 24h mean funding -> LONG coin (+ SHORT beta * hedge), held hold_days."""
    close_df = panel["close"]
    fsum_df = panel["fund_sum"]
    fmean_df = panel["fund_mean"]
    fcnt_df = panel["fund_cnt"]
    h_close = panel["ref_close"][hedge_sym]
    h_fsum = panel["ref_fund_sum"][hedge_sym]

    r_alt = close_df.pct_change(fill_method=None)
    r_h = h_close.pct_change(fill_method=None)
    days = close_df.index
    day_idx = {d: i for i, d in enumerate(days)}

    # Precompute causal rolling 60d beta (using returns up to day d inclusive, strictly <= d 00:00)
    var_h = r_h.rolling(60, min_periods=40).var()
    betas = pd.DataFrame({s: r_alt[s].rolling(60, min_periods=40).cov(r_h) / var_h for s in close_df.columns}, index=days)

    def eval_event(sym, i0):
        i1 = i0 + hold_days
        if i1 >= len(days):
            return None
        d0, d1 = days[i0], days[i1]
        p_c0, p_c1 = close_df.iat[i0, close_df.columns.get_loc(sym)], close_df.iat[i1, close_df.columns.get_loc(sym)]
        p_h0, p_h1 = h_close.iat[i0], h_close.iat[i1]
        if not (np.isfinite(p_c0) and np.isfinite(p_c1) and p_c0 > 0 and np.isfinite(p_h0) and np.isfinite(p_h1) and p_h0 > 0):
            return None
        beta = 0.0 if naked else float(betas.iat[i0, betas.columns.get_loc(sym)])
        if not naked and (not np.isfinite(beta) or beta < 0):
            return None
        gross = (p_c1 / p_c0 - 1.0) - beta * (p_h1 / p_h0 - 1.0)
        # Funding over (d0, d1] = days[i0+1 .. i1]: LONG alt pays -f_alt (positive if f_alt < 0!), SHORT hedge gets +beta * f_hedge
        col_i = fsum_df.columns.get_loc(sym)
        f_alt = float(fsum_df.iloc[i0 + 1:i1 + 1, col_i].sum())
        f_h = float(h_fsum.iloc[i0 + 1:i1 + 1].sum())
        fund_net = -f_alt + beta * f_h
        cost = (1.0 + abs(beta)) * 2.0 * taker_side
        cost_2x = (1.0 + abs(beta)) * 4.0 * taker_side
        return {
            "coin": sym,
            "t": str(d0.date()),
            "dt": d0,
            "i0": i0,
            "i1": i1,
            "beta": beta,
            "gross": gross,
            "fund_alt": -f_alt,
            "fund_hedge": beta * f_h,
            "fund_net": fund_net,
            "cost": cost,
            "net": gross + fund_net - cost,
            "net_2x": gross + fund_net - cost_2x,
        }

    # Collect non-overlapping events per coin within [SEL0, END - hold_days]
    events = []
    ev_day_sets = {s: set() for s in close_df.columns}
    for sym in sorted(close_df.columns):
        next_allowed = 0
        for i, d in enumerate(days):
            if d < rc.SEL0 or d >= rc.END - pd.Timedelta(days=hold_days):
                continue
            if i < next_allowed:
                continue
            if not elig_df.at[d, sym]:
                continue
            if fcnt_df.at[d, sym] < 2:
                continue
            fm = fmean_df.at[d, sym]
            if not np.isfinite(fm) or fm > thr:
                continue
            tr = eval_event(sym, i)
            if tr is not None:
                tr["trigger_fund_bps"] = round(float(fm * 1e4), 2)
                events.append(tr)
                for k in range(max(0, i - hold_days), min(len(days), i + hold_days + 1)):
                    ev_day_sets[sym].add(k)
                next_allowed = i + hold_days

    df = pd.DataFrame(events)
    if df.empty:
        return {"events": 0, "status": "RED"}

    # Build daily MTM portfolio (pos_weight=0.25, cap total alt notional <= 1.0)
    port_days = days[(days >= rc.SEL0) & (days < rc.END)]
    active_by_i = {i: [] for i in range(len(days))}
    for _, r in df.iterrows():
        for k in range(int(r["i0"]) + 1, int(r["i1"]) + 1):
            active_by_i[k].append(r)

    net_mtm = pd.Series(0.0, index=days)
    net_mtm_2x = pd.Series(0.0, index=days)
    price_mtm = pd.Series(0.0, index=days)
    fund_mtm = pd.Series(0.0, index=days)
    for k in range(1, len(days)):
        items = active_by_i[k]
        if not items:
            continue
        w_each = min(0.25, 1.0 / len(items))
        dp = dfu = dc = 0.0
        for r in items:
            sym = r["coin"]
            beta = float(r["beta"])
            rc1 = float(r_alt.iat[k, r_alt.columns.get_loc(sym)])
            rh1 = float(r_h.iat[k])
            if not np.isfinite(rc1):
                rc1 = -DELIST_PENALTY
            if not np.isfinite(rh1):
                rh1 = 0.0
            fa = float(fsum_df.iat[k, fsum_df.columns.get_loc(sym)])
            fh = float(h_fsum.iat[k])
            c_step = 0.0
            if k == int(r["i0"]) + 1:
                c_step += (1.0 + abs(beta)) * taker_side
            if k == int(r["i1"]):
                c_step += (1.0 + abs(beta)) * taker_side
            dp += w_each * (rc1 - beta * rh1)
            dfu += w_each * (-fa + beta * fh)
            dc += w_each * c_step
        price_mtm.iat[k] = dp
        fund_mtm.iat[k] = dfu
        net_mtm.iat[k] = dp + dfu - dc
        net_mtm_2x.iat[k] = dp + dfu - 2.0 * dc

    net_s = net_mtm.reindex(port_days)
    net_s_2x = net_mtm_2x.reindex(port_days)
    price_s = price_mtm.reindex(port_days)
    fund_s = fund_mtm.reindex(port_days)

    # Same-coin, same-calendar-month random control
    pools_month = {}
    for sym in df["coin"].unique():
        by_m = {}
        for i, d in enumerate(days):
            if d < rc.SEL0 or d >= rc.END - pd.Timedelta(days=hold_days):
                continue
            if i in ev_day_sets[sym] or not elig_df.at[d, sym]:
                continue
            by_m.setdefault(d.tz_convert(None).to_period("M"), []).append(i)
        pools_month[sym] = by_m

    rng = np.random.default_rng(seed)
    cache = {}

    def eval_cached(sym, i0):
        key = (sym, i0)
        if key not in cache:
            tr = eval_event(sym, i0)
            cache[key] = tr["net"] if tr else np.nan
        return cache[key]

    coins_arr = df["coin"].tolist()
    months_arr = [pd.Timestamp(t).tz_convert(None).to_period("M") for t in df["dt"]]
    null_mon = np.empty(n_null)
    for rep in range(n_null):
        vals = []
        for sym, per in zip(coins_arr, months_arr):
            cand = pools_month[sym].get(per)
            if not cand:
                continue
            v = eval_cached(sym, cand[int(rng.integers(len(cand)))])
            if np.isfinite(v):
                vals.append(v)
        null_mon[rep] = float(np.mean(vals)) if vals else np.nan

    obs_mean = float(df["net"].mean())
    p_month = float(np.nanmean(null_mon >= obs_mean))
    boot = block_bootstrap_p(net_s, block_len=14, reps=2000, seed=seed)
    per_stats = rc.periods(net_s)
    per_stats["all"] = rc.perf(net_s)
    per_stats["all_2x"] = rc.perf(net_s_2x)
    by_year = {}
    for y, g in df.groupby(df["dt"].dt.year):
        by_year[str(int(y))] = {
            "n": int(len(g)),
            "mean_bps": round(float(g["net"].mean() * 1e4), 1),
            "median_bps": round(float(g["net"].median() * 1e4), 1),
            "hit": round(float((g["net"] > 0).mean()), 3),
            "gross_bps": round(float(g["gross"].mean() * 1e4), 1),
            "fund_bps": round(float(g["fund_net"].mean() * 1e4), 1),
        }
    return {
        "events": int(len(df)),
        "coins_active": int(df["coin"].nunique()),
        "mean_bps": round(obs_mean * 1e4, 1),
        "median_bps": round(float(df["net"].median() * 1e4), 1),
        "hit": round(float((df["net"] > 0).mean()), 3),
        "gross_bps": round(float(df["gross"].mean() * 1e4), 1),
        "fund_bps": round(float(df["fund_net"].mean() * 1e4), 1),
        "cost_bps": round(float(df["cost"].mean() * 1e4), 1),
        "stress_2x_bps": round(float(df["net_2x"].mean() * 1e4), 1),
        "worst_bps": round(float(df["net"].min() * 1e4), 1),
        "best_bps": round(float(df["net"].max() * 1e4), 1),
        "null_month_bps": round(float(np.nanmean(null_mon) * 1e4), 1),
        "p_month": round(p_month, 4),
        "t_week": round(float(rc.tstat_clustered(df["net"].to_numpy(), df["dt"].to_numpy(), freq="7D")), 2),
        "bootstrap": boot,
        "periods": per_stats,
        "regularity": regularity_stats(net_s),
        "annual_decomp_pct": {
            "price": round(float(price_s.mean() * 365 * 100), 2),
            "funding": round(float(fund_s.mean() * 365 * 100), 2),
            "net": round(float(net_s.mean() * 365 * 100), 2),
        },
        "by_year": by_year,
        "contribution": rc.contribution(net_s),
        "net_series": net_s,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    panel = load_coin_panel()
    close_df = panel["close"]
    elig_df = eligible_mask(close_df, panel["qvol"])
    days = close_df.index
    mask = (days >= rc.SEL0) & (days < rc.END)

    # Universe diagnostics
    elig_counts = elig_df.loc[mask].sum(axis=1)
    uni_info = {
        "total_local_alts": int(close_df.shape[1]),
        "eligible_min": int(elig_counts.min()),
        "eligible_median": int(elig_counts.median()),
        "eligible_max": int(elig_counts.max()),
        "eligible_by_year_median": {str(y): int(elig_counts[elig_counts.index.year == y].median()) for y in sorted(set(elig_counts.index.year))},
    }

    # ---- Family 1: Weekly Cross-Sectional Momentum ----
    rand_k4 = run_xs_random_control(close_df, panel["fund_sum"], elig_df, k=4, rebal_weekday=6, reps=500, seed=SEED)
    f1_variants = [("XSM_7D_K4", "7D", 4, 6), ("XSM_14D_K4", "14D", 4, 6), ("XSM_7_21_K4", "7_21", 4, 6)]
    f1_desc = [("XSM_7D_K3_SMALL", "7D", 3, 6), ("XSM_7D_K4_DELAY1D", "7D", 4, 0), ("XSM_14D_K4_DELAY1D", "14D", 4, 0)]

    f1_res = {}
    f1_series = {}
    for name, mode, k, wd in f1_variants + f1_desc:
        w = build_xs_momentum_weights(close_df, elig_df, mode, k=k, rebal_weekday=wd)
        net, px, fu, co, turn = simulate_xs_weights(close_df, panel["fund_sum"], w, taker_side=TAKER_SIDE)
        net_2x, _, _, _, _ = simulate_xs_weights(close_df, panel["fund_sum"], w, taker_side=2 * TAKER_SIDE)
        s = net.loc[mask]
        s2 = net_2x.loc[mask]
        boot = block_bootstrap_p(s, block_len=14, reps=2000, seed=SEED)
        per = rc.periods(s)
        per["all"] = rc.perf(s)
        per["all_2x"] = rc.perf(s2)
        yrs = {str(y): round(rc.sharpe(s[s.index.year == y]), 2) for y in sorted(set(s.index.year))}
        p_rand = round(float(np.mean(rand_k4 >= rc.sharpe(s))), 4) if k == 4 else None
        f1_res[name] = {
            "mode": mode,
            "k": k,
            "rebal_weekday": wd,
            "turnover_yr": round(float(turn.loc[mask].sum() / (len(s) / 365.0)), 1),
            "annual_decomp_pct": {
                "price": round(float(px.loc[mask].mean() * 365 * 100), 2),
                "funding": round(float(fu.loc[mask].mean() * 365 * 100), 2),
                "cost": round(float(-co.loc[mask].mean() * 365 * 100), 2),
                "net": round(float(s.mean() * 365 * 100), 2),
            },
            "bootstrap": boot,
            "rand_k4_median_sharpe": round(float(np.median(rand_k4)), 2),
            "p_rand": p_rand,
            "periods": per,
            "yearly_sharpe": yrs,
            "regularity": regularity_stats(s),
            "contribution": rc.contribution(s),
        }
        f1_series[name] = s

    f1_pvals = {n: f1_res[n]["bootstrap"]["p_le_0"] for n, _, _, _ in f1_variants}
    f1_q = bh_adjust(f1_pvals)
    for n, _, _, _ in f1_variants:
        x = f1_res[n]
        x["bh_q"] = round(f1_q[n], 4)
        ok = (
            x["bootstrap"]["p_le_0"] <= 0.10
            and x["bh_q"] <= 0.20
            and x["periods"]["half1"]["sharpe"] >= 0
            and x["periods"]["half2"]["sharpe"] >= 0
            and x["periods"]["test"]["sharpe"] >= 0
            and x["periods"]["all_2x"]["sharpe"] > 0
            and (x["p_rand"] is not None and x["p_rand"] <= 0.10)
        )
        x["status"] = "PAPER-IZLEME" if ok else "RED"

    # ---- Family 2: Extreme Negative Funding ----
    f2_res = {}
    f2_series = {}
    for name, thr, hsym, naked in (
        ("ENF_3BP_H3", -0.0003, "BTC", False),
        ("ENF_5BP_H3", -0.0005, "BTC", False),
        ("ENF_3BP_NAKED_DESC", -0.0003, "BTC", True),
        ("ENF_3BP_ETH_DESC", -0.0003, "ETH", False),
        ("ENF_3BP_SOL_DESC", -0.0003, "SOL", False),
    ):
        r = run_extreme_neg_funding(panel, elig_df, thr=thr, hold_days=3, hedge_sym=hsym, naked=naked, n_null=2000, seed=SEED)
        s = r.pop("net_series", pd.Series(dtype=float))
        f2_res[name] = r
        f2_series[name] = s

    f2_primary = ("ENF_3BP_H3", "ENF_5BP_H3")
    f2_pvals = {n: f2_res[n]["bootstrap"]["p_le_0"] for n in f2_primary if f2_res[n].get("events", 0) > 0}
    f2_q = bh_adjust(f2_pvals)
    for n in f2_primary:
        x = f2_res[n]
        if x.get("events", 0) == 0:
            x["status"] = "RED"
            continue
        x["bh_q"] = round(f2_q[n], 4)
        ok = (
            x["events"] >= 30
            and x["bootstrap"]["p_le_0"] <= 0.10
            and x["bh_q"] <= 0.20
            and x["p_month"] <= 0.10
            and x["periods"]["half1"]["sharpe"] >= 0
            and x["periods"]["half2"]["sharpe"] >= 0
            and x["periods"]["test"]["sharpe"] >= 0
            and x["periods"]["all_2x"]["sharpe"] > 0
        )
        x["status"] = "PAPER-IZLEME" if ok else "RED"

    raw_dir = OUT / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "binance_alts_single_venue_v1",
        "plan": PLAN,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "universe": uni_info,
        "family1_xs_momentum": f1_res,
        "family2_ext_neg_funding": f2_res,
    }
    (raw_dir / "binance_alts.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    pd.DataFrame({**f1_series, **{k: v for k, v in f2_series.items() if not v.empty}}).to_csv(raw_dir / "daily_returns.csv")

    if not args.no_ledger:
        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        for n, _, _, _ in f1_variants:
            x = f1_res[n]
            append_ledger(LEDGER, {
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "name": n,
                "family": "binance_xs_mom_v1",
                "source": "xs_price_momentum",
                "plan": PLAN,
                "code_sha": code_sha + n,
                "commit": commit,
                "tool_dirty": dirty,
                "hold": 7,
                "posthoc": False,
                "trades": int(round(x["turnover_yr"] * 4.6)),
                "sharpe": x["periods"]["all"]["sharpe"],
                "p": x["bootstrap"]["p_le_0"],
                "q": x["bh_q"],
                "dsr": None,
                "status": x["status"],
                "flags": ["BINANCE_ONLY", "MARKET_NEUTRAL"],
            })
        for n in f2_primary:
            x = f2_res[n]
            if x.get("events", 0) == 0:
                continue
            append_ledger(LEDGER, {
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "name": n,
                "family": "binance_ext_neg_funding_v1",
                "source": "extreme_neg_funding",
                "plan": PLAN,
                "code_sha": code_sha + n,
                "commit": commit,
                "tool_dirty": dirty,
                "hold": 3,
                "posthoc": False,
                "trades": x["events"],
                "sharpe": x["periods"]["all"]["sharpe"],
                "p": x["bootstrap"]["p_le_0"],
                "q": x["bh_q"],
                "dsr": None,
                "status": x["status"],
                "flags": ["BINANCE_ONLY", "BETA_HEDGED"],
            })

    print("=== UNIVERSE ===", uni_info)
    print("\n=== FAMILY 1: WEEKLY CROSS-SECTIONAL MOMENTUM (Binance only, REAL_USDT_BNB + funding) ===")
    for n, x in f1_res.items():
        p = x["periods"]
        rg = x["regularity"]
        print(
            f"{n:18s} | {x.get('status','DESC'):12s} | Sh={p['all']['sharpe']:+5.2f} (h1={p['half1']['sharpe']:+5.2f} h2={p['half2']['sharpe']:+5.2f} tst={p['test']['sharpe']:+5.2f}) | "
            f"2x={p['all_2x']['sharpe']:+5.2f} | tot={p['all']['total_pct']:+6.1f}% DD={p['all']['max_dd_pct']:6.1f}% | "
            f"posMo={rg['pos_months_pct']:4.1f}% uw={rg['max_underwater_days']:3d}d ex20={rg['sharpe_ex_best20']:+5.2f} | "
            f"P={x['bootstrap']['p_le_0']} q={x.get('bh_q')} pR={x['p_rand']} | F1rho={x['contribution']['corr']['CROWD_F1']}"
        )
    print("\n=== FAMILY 2: EXTREME NEGATIVE FUNDING (Binance only, REAL_USDT_BNB + funding) ===")
    for n, x in f2_res.items():
        if x.get("events", 0) == 0:
            print(n, "NO EVENTS")
            continue
        p = x["periods"]
        rg = x["regularity"]
        print(
            f"{n:18s} | {x.get('status','DESC'):12s} | n={x['events']:3d} ({x['coins_active']}c) mean={x['mean_bps']:+6.1f} med={x['median_bps']:+6.1f} hit={x['hit']*100:4.1f}% "
            f"(gross={x['gross_bps']:+6.1f} fund={x['fund_bps']:+5.1f}) | "
            f"Sh={p['all']['sharpe']:+5.2f} (h1={p['half1']['sharpe']:+5.2f} h2={p['half2']['sharpe']:+5.2f} tst={p['test']['sharpe']:+5.2f}) 2x={p['all_2x']['sharpe']:+5.2f} | "
            f"DD={p['all']['max_dd_pct']:6.1f}% posMo={rg['pos_months_pct']:4.1f}% | P={x['bootstrap']['p_le_0']} q={x.get('bh_q')} pMon={x['p_month']} | F1rho={x['contribution']['corr']['CROWD_F1']}"
        )


if __name__ == "__main__":
    main()
