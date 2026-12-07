"""Pillar 1A: True Fixed-Contract-Quantity (Fixed-Qty) & Microstructure Reality Audit for Motor 2 (XSM).

Audits `xsm_quant_harvest` (669-coin Binance USD-M universe, 2022-03-01 to 2026-10-14) by replacing
the old daily-notional-reset simulator with a true locked contract quantity simulator (`q = side / entry`),
mark-value-proportional funding (`pc / entry`) with intraday exit funding fraction (`intraday_fund_frac=0.5`),
closing-notional-proportional exit/stop/delist costs, harsh delist + taker-TP stress, and exact
directional drift measurement when early TP fills break dollar-neutrality.

Outputs:
  - analysis/reports/quant_audit_20261206/xsm_fixed_qty_audit.json
  - analysis/reports/quant_audit_20261206/xsm_fixed_qty_audit.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import f1_profit_taking as pt  # noqa: E402
import f1_quant_harvest as qh  # noqa: E402
import research_core as rc  # noqa: E402
import research_eval as re  # noqa: E402
import xsm_quant_harvest as xqh  # noqa: E402

DAY = pd.Timedelta(days=1)
OUT = ROOT / "analysis/reports/quant_audit_20261206"
SNAP = xqh.SNAP
SEED = 20261206


def simulate_leg_fixed_qty(
    ks: pd.DataFrame | None,
    fd_s: pd.Series | dict | None,
    d0: pd.Timestamp,
    side: float,
    sigma_30: float,
    tp_mult: float | None = 3.0,
    tp_lo: float = 0.10,
    tp_hi: float = 0.45,
    tp_cost: float = 0.00018,
    entry_cost: float = 0.0005,
    exit_cost: float = 0.0005,
    stop_slip: float = 0.0005,
    delist_pen: float = 0.01,
    intraday_fund_frac: float = 0.5,
):
    """Simulate one 7-day XSM leg with locked contract quantity (zero daily notional reset).

    Unit initial notional = 1.0 at entry -> locked contract quantity q = side / entry.
    Conservative stop-first tie-break on same-day dual touch.
    """
    if ks is None or d0 not in ks.index:
        return None, dict(how="missing", tp_fills=0, stopped=False, mfe=0.0, tot=0.0)
    entry = float(ks.at[d0, "open"])
    if not np.isfinite(entry) or entry <= 0:
        return None, dict(how="missing", tp_fills=0, stopped=False, mfe=0.0, tot=0.0)

    side = float(side)
    q = side / entry
    stop_lvl = entry * (0.50 if side > 0 else 1.50)

    pc = entry
    rows: dict[pd.Timestamp, float] = {}
    tp_fills = 0
    stopped = False
    mfe = 0.0
    how = "time"

    for h in range(7):
        t = d0 + h * DAY
        if t not in ks.index:
            how = "delist"
            if rows:
                rows[max(rows)] -= (pc / entry) * delist_pen
            break

        o = float(ks.at[t, "open"])
        hi = float(ks.at[t, "high"])
        lo = float(ks.at[t, "low"])
        cl = float(ks.at[t, "close"])
        if not (np.isfinite(o) and np.isfinite(hi) and np.isfinite(lo) and np.isfinite(cl)):
            how = "delist"
            if rows:
                rows[max(rows)] -= (pc / entry) * delist_pen
            break

        raw_fr = fd_s.get(t, 0.0) if fd_s is not None and len(fd_s) else 0.0
        fr = float(raw_fr) if (raw_fr is not None and np.isfinite(raw_fr)) else 0.0

        fav = (hi / entry - 1.0) if side > 0 else (1.0 - lo / entry)
        if fav > mfe:
            mfe = fav

        # 1) Check STOP50 FIRST (strictly conservative tie-break)
        stop_hit = False
        stop_px = cl
        if side > 0 and ((h > 0 and o <= stop_lvl) or lo <= stop_lvl):
            stop_hit = True
            stop_px = min(o, stop_lvl) if (h > 0 and o <= stop_lvl) else stop_lvl
        elif side < 0 and ((h > 0 and o >= stop_lvl) or hi >= stop_lvl):
            stop_hit = True
            stop_px = max(o, stop_lvl) if (h > 0 and o >= stop_lvl) else stop_lvl

        if stop_hit:
            day_net = (
                q * (stop_px - pc)
                - side * (pc / entry) * fr * intraday_fund_frac
                - (stop_px / entry) * (exit_cost + stop_slip)
            )
            if h == 0:
                day_net -= entry_cost
            rows[t] = day_net
            stopped = True
            how = "stop"
            break

        # 2) Check causal resting LIMIT reduceOnly TP SECOND
        tp_hit = False
        tp_px = np.nan
        if tp_mult is not None:
            dist = float(np.clip(tp_mult * sigma_30, tp_lo, tp_hi))
            tp_px = pc * (1.0 + side * dist)
            if np.isfinite(tp_px):
                if side > 0 and hi >= tp_px:
                    tp_hit = True
                elif side < 0 and lo <= tp_px:
                    tp_hit = True

        if tp_hit:
            day_net = (
                q * (tp_px - pc)
                - side * (pc / entry) * fr * intraday_fund_frac
                - (tp_px / entry) * tp_cost
            )
            if h == 0:
                day_net -= entry_cost
            rows[t] = day_net
            tp_fills += 1
            how = "tp"
            break

        # 3) Normal hold / time exit at h == 6
        day_net = q * (cl - pc) - side * (pc / entry) * fr * 1.0
        if h == 0:
            day_net -= entry_cost
        if h == 6:
            day_net -= (cl / entry) * exit_cost
        rows[t] = day_net
        pc = cl

    tot = float(sum(rows.values()))
    return rows, dict(how=how, tp_fills=tp_fills, stopped=stopped, mfe=mfe, tot=tot)


def paired_month_block_bootstrap(
    base: pd.Series,
    variant: pd.Series,
    reps: int = 2000,
    seed: int = SEED,
) -> dict:
    """Paired calendar-month block bootstrap of Sharpe gain (variant - base)."""
    df = pd.DataFrame({"base": base, "var": variant}).dropna()
    idx = df.index.tz_convert(None) if df.index.tz is not None else df.index
    months = idx.to_period("M")
    uniq = months.unique()
    arr_df = df.to_numpy(dtype=float)
    groups = [arr_df[np.asarray(months == m)] for m in uniq]
    n_m = len(groups)

    def _sr(arr: np.ndarray) -> float:
        sd = arr.std(ddof=1)
        return float(arr.mean() / sd * math.sqrt(365)) if len(arr) > 20 and sd > 0 else 0.0

    b_arr = df["base"].to_numpy(dtype=float)
    v_arr = df["var"].to_numpy(dtype=float)
    obs_gain = _sr(v_arr) - _sr(b_arr)
    obs_net_diff_pct = float((v_arr.sum() - b_arr.sum()) * 100.0)

    rng = np.random.default_rng(seed)
    gains = np.empty(reps, dtype=float)
    net_diffs = np.empty(reps, dtype=float)
    for r in range(reps):
        picks = rng.integers(0, n_m, size=n_m)
        samp = np.vstack([groups[i] for i in picks])
        gains[r] = _sr(samp[:, 1]) - _sr(samp[:, 0])
        net_diffs[r] = float((samp[:, 1].sum() - samp[:, 0].sum()) * 100.0)

    return dict(
        n_months=int(n_m),
        reps=int(reps),
        sharpe_gain=round(obs_gain, 4),
        p_gain_le_0=round(float(np.mean(gains <= 0.0)), 4),
        ci90=[round(float(np.quantile(gains, 0.05)), 3), round(float(np.quantile(gains, 0.95)), 3)],
        net_diff_pct=round(obs_net_diff_pct, 2),
        net_p_le_0=round(float(np.mean(net_diffs <= 0.0)), 4),
    )


def compute_metrics(series: pd.Series, idx_all: pd.DatetimeIndex, masks: dict) -> dict:
    """Compute full performance + pain scorecard matching repo conventions."""
    m_full = pd.Series(True, index=idx_all)
    perf = pt.full_metrics(series, m_full, masks)
    pain = qh.pain_scorecard(series)
    return dict(
        sharpe=perf["sharpe"],
        h1=perf["periods"]["half1"],
        h2=perf["periods"]["half2"],
        test=perf["periods"]["test"],
        last3m=perf["periods"]["last3m"],
        cagr_pct=perf["cagr_pct"],
        total_pct=perf["total_pct"],
        ex20_total_pct=perf["ex20_total_pct"],
        max_dd_pct=perf["max_dd_pct"],
        ulcer=pain["ulcer"],
        pos_mo_pct=pain["pos_mo_pct"],
        pos_wk_pct=pain["pos_wk_pct"],
        worst_day_pct=perf["worst_day_pct"],
        worst_mo_pct=pain["worst_mo_pct"],
        max_uw_days=pain["max_uw_days"],
        ann_vol_pct=perf["ann_vol_pct"],
    )


def summarize_exposure(
    net_nom: np.ndarray,
    gross_nom: np.ndarray,
    net_mtm: np.ndarray,
    gross_mtm: np.ndarray,
    tp_active: np.ndarray,
    rebal_mask: np.ndarray | None = None,
) -> dict:
    """Summarize daily directional drift (nominal & mark-to-market) across days and post-TP days."""
    abs_nom = np.abs(net_nom)
    abs_mtm = np.abs(net_mtm)
    out = dict(
        days=int(len(net_nom)),
        nominal=dict(
            mean_abs_net=round(float(abs_nom.mean()), 4),
            max_abs_net=round(float(abs_nom.max()), 4),
            p95_abs_net=round(float(np.quantile(abs_nom, 0.95)), 4),
            mean_signed_net=round(float(net_nom.mean()), 4),
            mean_gross=round(float(gross_nom.mean()), 4),
            pct_days_gt_10pct=round(float((abs_nom > 0.10).mean() * 100.0), 1),
            pct_days_gt_25pct=round(float((abs_nom > 0.25).mean() * 100.0), 1),
        ),
        mark_to_market=dict(
            mean_abs_net=round(float(abs_mtm.mean()), 4),
            max_abs_net=round(float(abs_mtm.max()), 4),
            p95_abs_net=round(float(np.quantile(abs_mtm, 0.95)), 4),
            mean_signed_net=round(float(net_mtm.mean()), 4),
            mean_gross=round(float(gross_mtm.mean()), 4),
            pct_days_gt_10pct=round(float((abs_mtm > 0.10).mean() * 100.0), 1),
            pct_days_gt_25pct=round(float((abs_mtm > 0.25).mean() * 100.0), 1),
        ),
    )

    n_tp = int(tp_active.sum())
    out["tp_active_days"] = n_tp
    out["tp_active_days_pct"] = round(float(tp_active.mean() * 100.0), 1)
    if n_tp > 0:
        out["post_tp_days"] = dict(
            nominal=dict(
                mean_abs_net=round(float(abs_nom[tp_active].mean()), 4),
                max_abs_net=round(float(abs_nom[tp_active].max()), 4),
                mean_signed_net=round(float(net_nom[tp_active].mean()), 4),
                mean_gross=round(float(gross_nom[tp_active].mean()), 4),
            ),
            mark_to_market=dict(
                mean_abs_net=round(float(abs_mtm[tp_active].mean()), 4),
                max_abs_net=round(float(abs_mtm[tp_active].max()), 4),
                mean_signed_net=round(float(net_mtm[tp_active].mean()), 4),
                mean_gross=round(float(gross_mtm[tp_active].mean()), 4),
            ),
        )
    else:
        out["post_tp_days"] = None

    if rebal_mask is not None and (~rebal_mask).any():
        nr = ~rebal_mask
        out["non_rebal_days_h1_to_h6"] = dict(
            days=int(nr.sum()),
            nominal_mean_abs_net=round(float(abs_nom[nr].mean()), 4),
            nominal_max_abs_net=round(float(abs_nom[nr].max()), 4),
            mtm_mean_abs_net=round(float(abs_mtm[nr].mean()), 4),
            mtm_max_abs_net=round(float(abs_mtm[nr].max()), 4),
        )
    return out


def run_model(cohorts, ohlc, f_hold, idx_all, sim_fn, keep_legs: bool = False) -> dict:
    """Run one leg simulator across all cohorts, returning ALL7, SUN, leg stats, and drift exposure."""
    n_days = len(idx_all)
    idx_pos = {dt: i for i, dt in enumerate(idx_all)}

    ret_wd = np.zeros((7, n_days), dtype=float)
    net_nom_wd = np.zeros((7, n_days), dtype=float)
    gross_nom_wd = np.zeros((7, n_days), dtype=float)
    net_mtm_wd = np.zeros((7, n_days), dtype=float)
    gross_mtm_wd = np.zeros((7, n_days), dtype=float)
    tp_active_wd = np.zeros((7, n_days), dtype=bool)
    sun_rebal_mask = np.zeros(n_days, dtype=bool)

    n_legs = n_missing = n_tp = n_stop = n_delist = n_time = 0
    tp_long = tp_short = stop_long = stop_short = 0
    mfe_sum = tot_sum = 0.0
    mfe20_n = mfe20_neg = 0
    delist_events = []
    worst_leg_ret = float("inf")
    leg_records = {} if keep_legs else None

    for d0, wd, longs, shorts, s_l, s_s in cohorts:
        if wd == 6 and d0 in idx_pos:
            sun_rebal_mask[idx_pos[d0]] = True
        wl = [0.50 / len(longs)] * len(longs)
        ws = [0.50 / len(shorts)] * len(shorts)
        in_eval = rc.SEL0 <= d0 < rc.END - 7 * DAY

        for side, syms, sigs, wts in ((1.0, longs, s_l, wl), (-1.0, shorts, s_s, ws)):
            for sym, sg, wt in zip(syms, sigs, wts):
                ks = ohlc.get(sym)
                rows, st = sim_fn(ks, f_hold.get(sym), d0, side, sg)
                if not rows:
                    if in_eval:
                        n_missing += 1
                    continue

                entry = float(ks.at[d0, "open"])
                signed_w = side * wt
                for dt, val in rows.items():
                    pos = idx_pos.get(dt)
                    if pos is None:
                        continue
                    ret_wd[wd, pos] += wt * val
                    mark_ratio = 1.0 if dt == d0 else float(ks.at[dt - DAY, "close"]) / entry
                    net_nom_wd[wd, pos] += signed_w
                    gross_nom_wd[wd, pos] += wt
                    net_mtm_wd[wd, pos] += signed_w * mark_ratio
                    gross_mtm_wd[wd, pos] += wt * mark_ratio

                if st["how"] == "tp":
                    for h in range(len(rows), 7):
                        pos = idx_pos.get(d0 + h * DAY)
                        if pos is not None:
                            tp_active_wd[wd, pos] = True

                if in_eval:
                    n_legs += 1
                    n_tp += st["tp_fills"]
                    n_stop += int(st["stopped"])
                    n_delist += int(st["how"] == "delist")
                    n_time += int(st["how"] == "time")
                    if st["tp_fills"] > 0:
                        if side > 0:
                            tp_long += 1
                        else:
                            tp_short += 1
                    if st["stopped"]:
                        if side > 0:
                            stop_long += 1
                        else:
                            stop_short += 1
                    if st["how"] == "delist":
                        last_t = max(rows)
                        mark_at_delist = float(ks.at[last_t, "close"]) / entry
                        delist_events.append(
                            dict(
                                sym=sym,
                                d0=str(d0.date()),
                                wd=int(wd),
                                side=int(side),
                                mark_ratio=round(mark_at_delist, 4),
                                tot_pct=round(st["tot"] * 100.0, 2),
                            )
                        )
                    if st["tot"] < worst_leg_ret:
                        worst_leg_ret = st["tot"]
                    mfe_sum += st["mfe"]
                    tot_sum += st["tot"]
                    if st["mfe"] >= 0.20:
                        mfe20_n += 1
                        if st["tot"] < 0:
                            mfe20_neg += 1
                    if keep_legs:
                        leg_records[(d0, wd, sym, int(side))] = dict(
                            tot=float(st["tot"]),
                            how=st["how"],
                            stopped=bool(st["stopped"]),
                            tp=int(st["tp_fills"]),
                        )

    all7 = pd.Series(ret_wd.mean(axis=0), index=idx_all, dtype=float)
    sun = pd.Series(ret_wd[6], index=idx_all, dtype=float)

    drift_all7 = summarize_exposure(
        net_nom_wd.mean(axis=0),
        gross_nom_wd.mean(axis=0),
        net_mtm_wd.mean(axis=0),
        gross_mtm_wd.mean(axis=0),
        tp_active_wd.any(axis=0),
    )
    drift_sun = summarize_exposure(
        net_nom_wd[6],
        gross_nom_wd[6],
        net_mtm_wd[6],
        gross_mtm_wd[6],
        tp_active_wd[6],
        rebal_mask=sun_rebal_mask,
    )

    giveback = round((1.0 - tot_sum / mfe_sum) * 100.0, 1) if mfe_sum > 0 else None
    stats = dict(
        legs=n_legs,
        missing=n_missing,
        time_exits=n_time,
        tp_fills=n_tp,
        tp_long=tp_long,
        tp_short=tp_short,
        stops=n_stop,
        stop_long=stop_long,
        stop_short=stop_short,
        delists=n_delist,
        delist_events=delist_events,
        worst_leg_ret_pct=round(worst_leg_ret * 100.0, 2) if np.isfinite(worst_leg_ret) else None,
        giveback_pct=giveback,
        mfe20_ended_neg_pct=round(mfe20_neg / mfe20_n * 100.0, 1) if mfe20_n else 0.0,
    )
    return dict(all7=all7, sun=sun, stats=stats, drift_all7=drift_all7, drift_sun=drift_sun, legs=leg_records)


def leg_reset_bias_forensics(old_legs: dict, fq_legs: dict) -> dict:
    """Compare matched legs (FQ minus OLD) across Long/Short winners, losers, stops, and delists."""
    buckets = {
        "long_all": [],
        "short_all": [],
        "long_win": [],
        "long_loss": [],
        "short_win": [],
        "short_loss": [],
        "stop_long": [],
        "stop_short": [],
        "delist_all": [],
    }
    for key, fq in fq_legs.items():
        old = old_legs.get(key)
        if old is None:
            continue
        side = key[3]
        diff_bps = (fq["tot"] - old["tot"]) * 10_000.0
        if side > 0:
            buckets["long_all"].append(diff_bps)
            (buckets["long_win"] if fq["tot"] > 0 else buckets["long_loss"]).append(diff_bps)
            if fq["stopped"]:
                buckets["stop_long"].append(diff_bps)
        else:
            buckets["short_all"].append(diff_bps)
            (buckets["short_win"] if fq["tot"] > 0 else buckets["short_loss"]).append(diff_bps)
            if fq["stopped"]:
                buckets["stop_short"].append(diff_bps)
        if fq["how"] == "delist":
            buckets["delist_all"].append(diff_bps)

    return {
        k: dict(
            n=int(len(v)),
            mean_diff_bps=round(float(np.mean(v)), 2) if v else 0.0,
            sum_diff_pct=round(float(np.sum(v)) / 100.0, 2) if v else 0.0,
        )
        for k, v in buckets.items()
    }


def _fmt_boot(b: dict | None) -> str:
    if not b:
        return "—"
    return f"{b['sharpe_gain']:+.3f} (P={b['p_gain_le_0']:.4f})"


def build_markdown(res: dict) -> str:
    """Format concise, evidence-linked Markdown audit report."""
    m = res["models"]
    ab = res["ablations"]
    lines = [
        "# Pillar 1A: XSM True Fixed-Qty & Microstructure Reality Audit",
        "",
        f"- **Date:** {res['generated_at']}",
        f"- **Universe:** {res['universe']['coins']} Binance USD-M coins (`{res['universe']['snapshot']}`), `{res['universe']['start']}` -> `{res['universe']['end']}` ({res['universe']['days']} eval days)",
        f"- **Old Parity Check (`xsm_quant_harvest`):** ALL7 Old BASE Sharpe `{m['OLD_BASE']['ALL7']['perf']['sharpe']:.2f}`, Old BOTH_SPIKE_30S Sharpe `{m['OLD_BOTH_SPIKE_30S']['ALL7']['perf']['sharpe']:.2f}`",
        "",
        "---",
        "",
        "## 1. Main Comparison: Daily-Reset vs True Fixed-Qty (669 Coins)",
        "",
        "### 1A. `XSM_ALL7` (7-Weekday Average, Primary Surface)",
        "",
        "| Model | Sharpe | h1 / h2 / test | CAGR % | MaxDD % | Ulcer | PosMo % | TP / Stop / Delist | Month-Boot vs FQ_BASE | Stat10 P |",
        "|---|---:|---|---:|---:|---:|---:|---|---|---:|",
    ]
    order = [
        ("OLD_BASE", "Old Reset BASE"),
        ("OLD_BOTH_SPIKE_30S", "Old Reset BOTH_SPIKE_30S"),
        ("FQ_BASE", "True Fixed-Qty BASE"),
        ("FQ_BOTH_SPIKE_30S", "True Fixed-Qty BOTH_SPIKE_30S"),
        ("FQ_BOTH_SPIKE_30S_HARSH", "Fixed-Qty SPIKE_30S Harsh (30% delist + 5bps TP)"),
    ]
    for key, label in order:
        r = m[key]
        p = r["ALL7"]["perf"]
        st = r["stats"]
        mb = _fmt_boot(r["ALL7"].get("month_boot_vs_fq_base"))
        sp = r["ALL7"].get("stat10_boot_vs_fq_base")
        sp_str = f"{sp['p_gain_le_0']:.4f}" if sp else "—"
        lines.append(
            f"| {label} | {p['sharpe']:.2f} | {p['h1']:.2f} / {p['h2']:.2f} / {p['test']:.2f} | "
            f"{p['cagr_pct']:.1f}% | {p['max_dd_pct']:.1f}% | {p['ulcer']:.2f} | {p['pos_mo_pct']:.1f}% | "
            f"{st['tp_fills']} / {st['stops']} / {st['delists']} | {mb} | {sp_str} |"
        )

    lines += [
        "",
        "### 1B. `XSM_SUN` (Sunday Weekday 6)",
        "",
        "| Model | Sharpe | h1 / h2 / test | CAGR % | MaxDD % | Ulcer | PosMo % | Month-Boot vs FQ_BASE | Stat10 P |",
        "|---|---:|---|---:|---:|---:|---:|---|---:|",
    ]
    for key, label in order:
        r = m[key]
        p = r["SUN"]["perf"]
        mb = _fmt_boot(r["SUN"].get("month_boot_vs_fq_base"))
        sp = r["SUN"].get("stat10_boot_vs_fq_base")
        sp_str = f"{sp['p_gain_le_0']:.4f}" if sp else "—"
        lines.append(
            f"| {label} | {p['sharpe']:.2f} | {p['h1']:.2f} / {p['h2']:.2f} / {p['test']:.2f} | "
            f"{p['cagr_pct']:.1f}% | {p['max_dd_pct']:.1f}% | {p['ulcer']:.2f} | {p['pos_mo_pct']:.1f}% | "
            f"{mb} | {sp_str} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Directional Drift Measurement (`abs(sum(signed_w))`)",
        "",
        "| Surface & Model | Nom Mean | Nom Max | Nom P95 | MTM Mean | MTM Max | MTM P95 | MTM Mean Signed | Mean Gross MTM | Days abs(Net)>10% (MTM) | TP-Active Days (MTM Mean / Max) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for surf in ("ALL7", "SUN"):
        for key, label in (("FQ_BASE", "FQ_BASE"), ("FQ_BOTH_SPIKE_30S", "FQ_BOTH_SPIKE_30S"), ("OLD_BASE", "OLD_BASE"), ("OLD_BOTH_SPIKE_30S", "OLD_BOTH_SPIKE_30S")):
            d = m[key][surf]["drift"]
            nm, mt = d["nominal"], d["mark_to_market"]
            tp_d = d["post_tp_days"]
            tp_str = f"{tp_d['mark_to_market']['mean_abs_net']:.4f} / {tp_d['mark_to_market']['max_abs_net']:.4f} ({d['tp_active_days_pct']:.1f}%)" if tp_d else "0.0%"
            lines.append(
                f"| `{surf}` {label} | {nm['mean_abs_net']:.4f} | {nm['max_abs_net']:.4f} | {nm['p95_abs_net']:.4f} | "
                f"{mt['mean_abs_net']:.4f} | {mt['max_abs_net']:.4f} | {mt['p95_abs_net']:.4f} | "
                f"{mt['mean_signed_net']:+.4f} | {mt['mean_gross']:.4f} | {mt['pct_days_gt_10pct']:.1f}% | {tp_str} |"
            )

    lines += [
        "",
        "---",
        "",
        "## 3. Microstructure Ablation & Forensics",
        "",
        "### 3A. Step-by-Step Bridge (ALL7 & SUN)",
        "",
        "| Variant | ALL7 Sharpe | ALL7 CAGR % | ALL7 MaxDD % | SUN Sharpe | SUN MaxDD % | Month-Boot P vs FQ_BASE (ALL7 / SUN) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in ab.items():
        pa, ps = r["ALL7"]["perf"], r["SUN"]["perf"]
        ba, bs = r["ALL7"]["month_boot_vs_fq_base"], r["SUN"]["month_boot_vs_fq_base"]
        lines.append(
            f"| `{name}` | {pa['sharpe']:.2f} | {pa['cagr_pct']:.1f}% | {pa['max_dd_pct']:.1f}% | "
            f"{ps['sharpe']:.2f} | {ps['max_dd_pct']:.1f}% | {ba['p_gain_le_0']:.4f} / {bs['p_gain_le_0']:.4f} |"
        )

    lines += ["", "### 3B. Daily-Reset Bias Forensics (`FQ - OLD` Matched Legs)", ""]
    for label, fdict in (("BASE", res["forensics"]["base_reset_bias"]), ("BOTH_SPIKE_30S", res["forensics"]["spike_reset_bias"])):
        lines.append(f"- **{label}**: " + ", ".join(f"`{k}` n={v['n']} mean={v['mean_diff_bps']:+.1f}bps (sum={v['sum_diff_pct']:+.1f}%)" for k, v in fdict.items()))

    lines += ["", "### 3C. Delist Events Under True Fixed-Qty", ""]
    for label, key in (("FQ_BASE", "FQ_BASE"), ("FQ_BOTH_SPIKE_30S", "FQ_BOTH_SPIKE_30S"), ("FQ_BOTH_SPIKE_30S_HARSH", "FQ_BOTH_SPIKE_30S_HARSH")):
        evs = m[key]["stats"]["delist_events"]
        lines.append(f"- **`{key}` ({len(evs)} leg-events):** " + (", ".join(f"{e['sym']}({e['d0']}, side={e['side']:+d}, mark={e['mark_ratio']:.2f}x, tot={e['tot_pct']:+.1f}%)" for e in evs) or "none"))

    if res.get("portfolio_synergy"):
        lines += ["", "### 3D. Portfolio Synergy Check (`H_SPIKE30_VOLCAP10 + 0.5 x XSM`)", ""]
        for k, v in res["portfolio_synergy"].items():
            lines.append(f"- `{k}`: Sharpe `{v['sharpe']:.2f}`, CAGR `{v['cagr_pct']:.1f}%`, MaxDD `{v['max_dd_pct']:.1f}%`, Ulcer `{v['ulcer']:.2f}`, PosMo `{v['pos_mo_pct']:.1f}%`, h1/h2/test `{v['h1']:.2f}/{v['h2']:.2f}/{v['test']:.2f}`")

    return "\n".join(lines) + "\n"


def run(out: Path = OUT) -> dict:
    close_sig, qvol_sig, ohlc, f_hold = xqh.load_universe()
    cohorts = xqh.precompute_cohorts(close_sig, qvol_sig, k=4)
    idx_all = pd.date_range(rc.SEL0, rc.END - DAY, freq="D", tz="UTC")
    masks = dict(
        half1=idx_all < rc.HALF,
        half2=(idx_all >= rc.HALF) & (idx_all < rc.SEL1),
        test=idx_all >= rc.SEL1,
        last3m=idx_all >= rc.L3,
    )

    spike_rule = dict(tp_kind="SPIKE", sides="BOTH", mult=3.0, lo=0.10, hi=0.45, frac=1.0, inv_vol=False)

    specs = {
        "OLD_BASE": dict(keep_legs=True, fn=lambda ks, fd, d0, side, sg: xqh.simulate_xsm_leg(ks, fd, d0, side, sg, None)),
        "OLD_BOTH_SPIKE_30S": dict(keep_legs=True, fn=lambda ks, fd, d0, side, sg: xqh.simulate_xsm_leg(ks, fd, d0, side, sg, spike_rule)),
        "FQ_BASE": dict(keep_legs=True, fn=lambda ks, fd, d0, side, sg: simulate_leg_fixed_qty(ks, fd, d0, side, sg, tp_mult=None)),
        "FQ_BOTH_SPIKE_30S": dict(keep_legs=True, fn=lambda ks, fd, d0, side, sg: simulate_leg_fixed_qty(ks, fd, d0, side, sg, tp_mult=3.0, tp_cost=0.00018, delist_pen=0.01, intraday_fund_frac=0.5)),
        "FQ_BOTH_SPIKE_30S_HARSH": dict(keep_legs=False, fn=lambda ks, fd, d0, side, sg: simulate_leg_fixed_qty(ks, fd, d0, side, sg, tp_mult=3.0, tp_cost=0.0005, delist_pen=0.30, intraday_fund_frac=0.5)),
    }

    ablation_specs = {
        "FQ_BOTH_SPIKE_30S_FUNDFRAC10": lambda ks, fd, d0, side, sg: simulate_leg_fixed_qty(ks, fd, d0, side, sg, tp_mult=3.0, tp_cost=0.00018, delist_pen=0.01, intraday_fund_frac=1.0),
        "FQ_BOTH_SPIKE_30S_TAKERTP_PEN1": lambda ks, fd, d0, side, sg: simulate_leg_fixed_qty(ks, fd, d0, side, sg, tp_mult=3.0, tp_cost=0.0005, delist_pen=0.01, intraday_fund_frac=0.5),
        "FQ_BOTH_SPIKE_30S_MAKERTP_PEN30": lambda ks, fd, d0, side, sg: simulate_leg_fixed_qty(ks, fd, d0, side, sg, tp_mult=3.0, tp_cost=0.00018, delist_pen=0.30, intraday_fund_frac=0.5),
        "FQ_BASE_PEN30": lambda ks, fd, d0, side, sg: simulate_leg_fixed_qty(ks, fd, d0, side, sg, tp_mult=None, delist_pen=0.30, intraday_fund_frac=0.5),
    }

    raw_runs = {k: run_model(cohorts, ohlc, f_hold, idx_all, sp["fn"], keep_legs=sp["keep_legs"]) for k, sp in specs.items()}
    ab_runs = {k: run_model(cohorts, ohlc, f_hold, idx_all, fn, keep_legs=False) for k, fn in ablation_specs.items()}

    fq_base_all7 = raw_runs["FQ_BASE"]["all7"]
    fq_base_sun = raw_runs["FQ_BASE"]["sun"]

    def _pack_surface(series: pd.Series, base_ref: pd.Series, drift: dict, compare: bool) -> dict:
        out_s = dict(perf=compute_metrics(series, idx_all, masks), drift=drift)
        if compare:
            out_s["month_boot_vs_fq_base"] = paired_month_block_bootstrap(base_ref, series)
            s10 = re.overlay_paired_gain(base_ref, series)["sharpe"]
            out_s["stat10_boot_vs_fq_base"] = dict(
                gain=round(s10["gain"], 4),
                p_gain_le_0=round(s10["p_gain_le_0"], 4),
                ci90=[round(x, 3) for x in s10["ci90"]],
            )
        return out_s

    models_out = {}
    for k, r in raw_runs.items():
        cmp_vs_fq = k != "FQ_BASE"
        models_out[k] = dict(
            stats=r["stats"],
            ALL7=_pack_surface(r["all7"], fq_base_all7, r["drift_all7"], cmp_vs_fq),
            SUN=_pack_surface(r["sun"], fq_base_sun, r["drift_sun"], cmp_vs_fq),
        )
        if k == "OLD_BOTH_SPIKE_30S":
            models_out[k]["ALL7"]["month_boot_vs_old_base"] = paired_month_block_bootstrap(raw_runs["OLD_BASE"]["all7"], r["all7"])
            models_out[k]["SUN"]["month_boot_vs_old_base"] = paired_month_block_bootstrap(raw_runs["OLD_BASE"]["sun"], r["sun"])

    ablations_out = {}
    for k, r in ab_runs.items():
        ablations_out[k] = dict(
            stats=r["stats"],
            ALL7=_pack_surface(r["all7"], fq_base_all7, r["drift_all7"], True),
            SUN=_pack_surface(r["sun"], fq_base_sun, r["drift_sun"], True),
        )

    forensics = dict(
        base_reset_bias=leg_reset_bias_forensics(raw_runs["OLD_BASE"]["legs"], raw_runs["FQ_BASE"]["legs"]),
        spike_reset_bias=leg_reset_bias_forensics(raw_runs["OLD_BOTH_SPIKE_30S"]["legs"], raw_runs["FQ_BOTH_SPIKE_30S"]["legs"]),
    )

    port_synergy = {}
    h_csv_path = ROOT / "analysis/reports/f1_quant_harvest_20261206/raw/f1_quant_harvest_daily.csv"
    if h_csv_path.exists():
        h_csv = pd.read_csv(h_csv_path, index_col=0, parse_dates=True)
        if h_csv.index.tz is None:
            h_csv.index = h_csv.index.tz_localize("UTC")
        h_spk = h_csv["H_SPIKE30_VOLCAP10"].reindex(idx_all).fillna(0.0)
        for k in ("FQ_BASE", "FQ_BOTH_SPIKE_30S", "FQ_BOTH_SPIKE_30S_HARSH"):
            port_synergy[f"H_SPK_plus_05_{k}_ALL7"] = compute_metrics(h_spk + 0.5 * raw_runs[k]["all7"], idx_all, masks)
            port_synergy[f"H_SPK_plus_05_{k}_SUN"] = compute_metrics(h_spk + 0.5 * raw_runs[k]["sun"], idx_all, masks)

    res = dict(
        schema_version="xsm_fixed_qty_audit_v1",
        generated_at=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        universe=dict(
            coins=int(len(ohlc)),
            snapshot=str(SNAP.relative_to(ROOT)).replace("\\", "/"),
            start=str(idx_all[0].date()),
            end=str(idx_all[-1].date()),
            days=int(len(idx_all)),
            cohorts=int(len(cohorts)),
        ),
        models=models_out,
        ablations=ablations_out,
        forensics=forensics,
        portfolio_synergy=port_synergy,
    )

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "xsm_fixed_qty_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "xsm_fixed_qty_audit.md").write_text(build_markdown(res), encoding="utf-8")
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    res = run(out=Path(a.out))
    print(json.dumps(
        {
            k: {
                "ALL7": v["ALL7"]["perf"],
                "ALL7_month_boot_p": v["ALL7"].get("month_boot_vs_fq_base", {}).get("p_gain_le_0"),
                "SUN": v["SUN"]["perf"],
                "SUN_month_boot_p": v["SUN"].get("month_boot_vs_fq_base", {}).get("p_gain_le_0"),
                "stats": {sk: sv for sk, sv in v["stats"].items() if sk != "delist_events"},
                "ALL7_drift_mtm": v["ALL7"]["drift"]["mark_to_market"],
                "SUN_drift_mtm": v["SUN"]["drift"]["mark_to_market"],
            }
            for k, v in res["models"].items()
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
