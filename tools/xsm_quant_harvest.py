"""XSM (XSM_ALL7 & XSM_7D_K4) quant profit-taking & inverse-vol leg-balancing study across 669 Binance USD-M coins.

Plan: analysis/reports/xsm_quant_harvest_20261206/PLAN_xsm_quant_harvest.md
8 fixed pre-registered variants across 3 families (STOP50 risk rule kept on every leg; conservative stop-first tie-break):
  Family 1 (xsm_spike_tp_v1):     BOTH_SPIKE_30S, BOTH_SPIKE_25S_HALF, SHORT_SPIKE_25S
  Family 2 (xsm_asym_tp_v1):      LONG_TP_25, LONG_TP_35, LONG_TP_25_HALF
  Family 3 (xsm_invvol_combo_v1): INV_VOL_LEGS, INV_VOL_SPIKE30
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import binance_alts_study as bas  # noqa: E402
import f1_profit_taking as pt  # noqa: E402
import f1_quant_harvest as qh  # noqa: E402
import research_core as rc  # noqa: E402
import smart_stops_study as ss  # noqa: E402
import xsm_full_universe as xfu  # noqa: E402

PLAN = "analysis/reports/xsm_quant_harvest_20261206/PLAN_xsm_quant_harvest.md"
OUT = ROOT / "analysis/reports/xsm_quant_harvest_20261206"
SNAP = ROOT / "data/snapshots/binance_um_1d_20261122"
DAY = pd.Timedelta(days=1)
MAKER_TP = pt.MAKER_SIDE
TAKER = bas.TAKER_SIDE
STOP_SLIP = ss.STOP_SLIP
DELIST_PEN = bas.DELIST_PENALTY

RULES = (
    ("BOTH_SPIKE_30S",      "xsm_spike_tp_v1",     dict(tp_kind="SPIKE", sides="BOTH",  mult=3.0, lo=0.10, hi=0.45, frac=1.0, inv_vol=False)),
    ("BOTH_SPIKE_25S_HALF", "xsm_spike_tp_v1",     dict(tp_kind="SPIKE", sides="BOTH",  mult=2.5, lo=0.08, hi=0.40, frac=0.5, inv_vol=False)),
    ("SHORT_SPIKE_25S",     "xsm_spike_tp_v1",     dict(tp_kind="SPIKE", sides="SHORT", mult=2.5, lo=0.08, hi=0.40, frac=1.0, inv_vol=False)),
    ("LONG_TP_25",          "xsm_asym_tp_v1",      dict(tp_kind="FIXED", sides="LONG",  tp=0.25, frac=1.0, inv_vol=False)),
    ("LONG_TP_35",          "xsm_asym_tp_v1",      dict(tp_kind="FIXED", sides="LONG",  tp=0.35, frac=1.0, inv_vol=False)),
    ("LONG_TP_25_HALF",     "xsm_asym_tp_v1",      dict(tp_kind="FIXED", sides="LONG",  tp=0.25, frac=0.5, inv_vol=False)),
    ("INV_VOL_LEGS",        "xsm_invvol_combo_v1", dict(tp_kind=None,    sides=None,    inv_vol=True)),
    ("INV_VOL_SPIKE30",     "xsm_invvol_combo_v1", dict(tp_kind="SPIKE", sides="BOTH",  mult=3.0, lo=0.10, hi=0.45, frac=1.0, inv_vol=True)),
)


def inv_vol_weights(sigmas: list[float], total_side_w: float = 0.50, lo: float = 0.04, hi: float = 0.25) -> list[float]:
    """Dollar-neutral inverse-vol weights summing to exactly total_side_w with iterative [lo, hi] projection."""
    raw = np.array([1.0 / max(float(s), 0.005) for s in sigmas], dtype=float)
    w = raw / raw.sum() * total_side_w
    for _ in range(10):
        w = np.clip(w, lo, hi)
        diff = total_side_w - w.sum()
        if abs(diff) < 1e-12:
            break
        free = (w > lo + 1e-12) if diff < 0 else (w < hi - 1e-12)
        if not free.any():
            break
        w[free] += diff * (w[free] / w[free].sum())
    return [float(x) for x in w]


def simulate_xsm_leg(
    ks: pd.DataFrame,
    fd_s: pd.Series,
    d0: pd.Timestamp,
    side: float,
    sigma_30: float,
    rule: dict | None,
    tp_cost: float = MAKER_TP,
    entry_cost: float = TAKER,
    exit_cost: float = TAKER,
    stop_slip: float = STOP_SLIP,
    delist_pen: float = DELIST_PEN,
):
    """Simulate one 7-day XSM leg with STOP50 + optional causal LIMIT reduceOnly TP (conservative stop-first tie-break)."""
    if ks is None or d0 not in ks.index:
        return None, dict(how="missing", tp_fills=0, stopped=False, mfe=0.0, tot=0.0)
    entry = float(ks.at[d0, "open"])
    if not np.isfinite(entry) or entry <= 0:
        return None, dict(how="missing", tp_fills=0, stopped=False, mfe=0.0, tot=0.0)

    stop_lvl = entry * (0.50 if side > 0 else 1.50)
    tp_kind = None if rule is None else rule.get("tp_kind")
    sides_ok = False
    if tp_kind is not None:
        sd = rule.get("sides")
        sides_ok = (sd == "BOTH") or (sd == "LONG" and side > 0) or (sd == "SHORT" and side < 0)
    tp_frac = float(rule.get("frac", 1.0)) if sides_ok else 0.0

    rem_w = 1.0
    tp_done = False
    pc = entry
    rows = {}
    tp_fills = 0
    stopped = False
    mfe = 0.0
    how = "time"

    for h in range(7):
        t = d0 + h * DAY
        if t not in ks.index:
            how = "delist"
            if rows:
                rows[max(rows)] -= rem_w * delist_pen
            break
        o, hi, lo, cl = (float(ks.at[t, c]) for c in ("open", "high", "low", "close"))
        fr = float(fd_s.get(t, 0.0)) if fd_s is not None and len(fd_s) else 0.0
        fav = (hi / entry - 1.0) if side > 0 else (1.0 - lo / entry)
        if fav > mfe:
            mfe = fav

        # 1) Check STOP50 FIRST (strictly conservative tie-break: if both stop and TP touched same day, stop wins)
        stop_hit = False
        stop_px = cl
        if side > 0 and ((h > 0 and o <= stop_lvl) or lo <= stop_lvl):
            stop_hit = True
            stop_px = min(o, stop_lvl) if (h > 0 and o <= stop_lvl) else stop_lvl
        elif side < 0 and ((h > 0 and o >= stop_lvl) or hi >= stop_lvl):
            stop_hit = True
            stop_px = max(o, stop_lvl) if (h > 0 and o >= stop_lvl) else stop_lvl

        if stop_hit:
            day_net = rem_w * (side * (stop_px / pc - 1.0) - side * fr - exit_cost - stop_slip)
            if h == 0:
                day_net -= entry_cost
            rows[t] = day_net
            stopped = True
            how = "stop"
            break

        # 2) Check causal resting LIMIT reduceOnly TP (if still eligible)
        tp_hit = False
        tp_px = np.nan
        if sides_ok and not tp_done:
            if tp_kind == "SPIKE":
                dist = float(np.clip(rule["mult"] * sigma_30, rule["lo"], rule["hi"]))
                tp_px = pc * (1.0 + side * dist)
            elif tp_kind == "FIXED":
                tp_px = entry * (1.0 + side * rule["tp"])
            if np.isfinite(tp_px):
                if side > 0 and hi >= tp_px:
                    tp_hit = True
                elif side < 0 and lo <= tp_px:
                    tp_hit = True

        if tp_hit:
            closed_w = rem_w * tp_frac
            keep_w = rem_w - closed_w
            day_net = closed_w * (side * (tp_px / pc - 1.0) - tp_cost) - rem_w * side * fr
            if keep_w > 0:
                day_net += keep_w * (side * (cl / pc - 1.0))
                if h == 6:
                    day_net -= keep_w * exit_cost
            if h == 0:
                day_net -= entry_cost
            rows[t] = day_net
            tp_fills += 1
            tp_done = True
            rem_w = keep_w
            if rem_w <= 1e-12:
                how = "tp"
                break
            pc = cl
            continue

        # 3) Normal hold day
        day_net = rem_w * (side * (cl / pc - 1.0) - side * fr)
        if h == 0:
            day_net -= entry_cost
        if h == 6:
            day_net -= rem_w * exit_cost
        rows[t] = day_net
        pc = cl

    tot = float(sum(rows.values()))
    return rows, dict(how=how, tp_fills=tp_fills, stopped=stopped, mfe=mfe, tot=tot)


def load_universe(snap=SNAP, days=xfu.DAYS):
    close_sig, qvol_sig, ohlc, f_hold = {}, {}, {}, {}
    for kp in sorted(snap.glob("*_1d.parquet")):
        sym = kp.name.replace("USDT_1d.parquet", "")
        k = pd.read_parquet(kp)
        if k.empty:
            continue
        t_sig = k.index + DAY
        close_sig[sym] = pd.Series(k["close"].to_numpy(dtype=float), index=t_sig).reindex(days)
        qvol_sig[sym] = pd.Series(k["quote_volume"].to_numpy(dtype=float), index=t_sig).reindex(days)
        ohlc[sym] = k[["open", "high", "low", "close"]].astype(float)
        fp = snap / f"{sym}USDT_funding.parquet"
        if fp.exists():
            f = pd.read_parquet(fp)["rate"]
            if len(f):
                dh = (f.index - pd.Timedelta(seconds=1)).floor("D")
                f_hold[sym] = f.groupby(dh).sum()
            else:
                f_hold[sym] = pd.Series(dtype=float)
        else:
            f_hold[sym] = pd.Series(dtype=float)
    return pd.DataFrame(close_sig, index=days), pd.DataFrame(qvol_sig, index=days), ohlc, f_hold


def precompute_cohorts(close_sig, qvol_sig, k=4):
    """Precompute exact (d0, weekday, longs, shorts, sigmas) for all 7 weekdays."""
    elig = bas.eligible_mask(close_sig, qvol_sig, min_vol=bas.MIN_MED_VOL_USD)
    ret1 = close_sig.pct_change(fill_method=None)
    sig30 = ret1.rolling(30, min_periods=20).std()
    r7 = close_sig.pct_change(7, fill_method=None)
    score = (r7 / sig30).where(elig)

    cohorts = []
    for d0 in close_sig.index:
        if d0 < rc.SEL0 - 7 * DAY or d0 >= rc.END:
            continue
        sc = score.loc[d0].dropna()
        if len(sc) < 2 * k + 4:
            continue
        order = sc.sort_values()
        shorts = list(order.index[:k])
        longs = list(order.index[-k:])
        s_l = [float(sig30.at[d0, s]) if np.isfinite(sig30.at[d0, s]) and sig30.at[d0, s] > 0 else 0.05 for s in longs]
        s_s = [float(sig30.at[d0, s]) if np.isfinite(sig30.at[d0, s]) and sig30.at[d0, s] > 0 else 0.05 for s in shorts]
        cohorts.append((d0, int(d0.weekday()), longs, shorts, s_l, s_s))
    return cohorts


def run_rule(cohorts, ohlc, f_hold, idx_all, rule, tp_cost=MAKER_TP):
    """Return daily return series for ALL7 (mean of 7 weekdays) and SUN (weekday 6), plus leg stats."""
    by_wd = {wd: pd.Series(0.0, index=idx_all, dtype=float) for wd in range(7)}
    use_iv = bool(rule and rule.get("inv_vol"))
    n_tp = n_stop = n_legs = 0
    mfe_sum = tot_sum = 0.0
    mfe20_n = mfe20_neg = 0

    for d0, wd, longs, shorts, s_l, s_s in cohorts:
        wl = inv_vol_weights(s_l, 0.50) if use_iv else [0.50 / len(longs)] * len(longs)
        ws = inv_vol_weights(s_s, 0.50) if use_iv else [0.50 / len(shorts)] * len(shorts)
        ser = by_wd[wd]
        for side, syms, sigs, wts in ((1.0, longs, s_l, wl), (-1.0, shorts, s_s, ws)):
            for sym, sg, wt in zip(syms, sigs, wts):
                rows, st = simulate_xsm_leg(ohlc.get(sym), f_hold.get(sym), d0, side, sg, rule, tp_cost=tp_cost)
                if not rows:
                    continue
                for dt, val in rows.items():
                    if dt in ser.index:
                        ser.at[dt] += wt * val
                if rc.SEL0 <= d0 < rc.END - 7 * DAY:
                    n_legs += 1
                    n_tp += st["tp_fills"]
                    n_stop += int(st["stopped"])
                    mfe_sum += st["mfe"]
                    tot_sum += st["tot"]
                    if st["mfe"] >= 0.20:
                        mfe20_n += 1
                        if st["tot"] < 0:
                            mfe20_neg += 1

    all7 = pd.concat([by_wd[wd] for wd in range(7)], axis=1).mean(axis=1)
    sun = by_wd[6]
    giveback = round((1.0 - tot_sum / mfe_sum) * 100.0, 1) if mfe_sum > 0 else None
    return all7, sun, dict(
        legs=n_legs, tp_fills=n_tp, stops=n_stop,
        giveback_pct=giveback,
        mfe20_ended_neg_pct=round(mfe20_neg / mfe20_n * 100.0, 1) if mfe20_n else 0.0,
    )


def run(out=OUT, ledger=True):
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain
    import xsm_stops_minute as xsm_m

    close_sig, qvol_sig, ohlc, f_hold = load_universe()
    cohorts = precompute_cohorts(close_sig, qvol_sig, k=4)
    idx_all = pd.date_range(rc.SEL0, rc.END - DAY, freq="D", tz="UTC")
    m_full = pd.Series(True, index=idx_all)
    masks = dict(
        half1=idx_all < rc.HALF,
        half2=(idx_all >= rc.HALF) & (idx_all < rc.SEL1),
        test=idx_all >= rc.SEL1,
        last3m=idx_all >= rc.L3,
    )

    # Exact 0.0 parity check on sample legs vs xsm_stops_minute.leg(..., fixed_stop=0.50)
    xsm_m.STATE["mode"] = "daily"
    par_diffs = []
    for d0, wd, longs, shorts, s_l, s_s in cohorts[:30]:
        if wd != 6:
            continue
        for side, sym, sg in ((1.0, longs[0], s_l[0]), (-1.0, shorts[0], s_s[0])):
            r1, _ = simulate_xsm_leg(ohlc.get(sym), f_hold.get(sym), d0, side, sg, None)
            r2, _ = xsm_m.leg(ohlc.get(sym), f_hold.get(sym), d0, 7, side, sg, None, 0.50)
            if r1 and r2 is not None and len(r2):
                r2d = r2.to_dict() if hasattr(r2, "to_dict") else r2
                all_k = set(r1) | set(r2d)
                par_diffs.append(max(abs(r1.get(k, 0.0) - r2d.get(k, 0.0)) for k in all_k))
    max_par = max(par_diffs) if par_diffs else 0.0
    assert max_par < 1e-12, f"XSM parity broken: {max_par}"

    base_all7, base_sun, base_st = run_rule(cohorts, ohlc, f_hold, idx_all, None, tp_cost=MAKER_TP)
    base_all7_tk, _, _ = run_rule(cohorts, ohlc, f_hold, idx_all, None, tp_cost=TAKER)
    b_vol = base_all7.std()
    base_dd = pt.full_metrics(base_all7, m_full, masks)["max_dd_pct"]

    # Load H + SPIKE30_VOLCAP10 daily returns for portfolio synergy check
    h_csv = pd.read_csv(ROOT / "analysis/reports/f1_quant_harvest_20261206/raw/f1_quant_harvest_daily.csv", index_col=0, parse_dates=True)
    if h_csv.index.tz is None:
        h_csv.index = h_csv.index.tz_localize("UTC")
    h_spk = h_csv["H_SPIKE30_VOLCAP10"].reindex(idx_all).fillna(0.0)

    refs = dict(
        ALL7=dict(perf=pt.full_metrics(base_all7, m_full, masks), pain=qh.pain_scorecard(base_all7), stats=base_st),
        SUN=dict(perf=pt.full_metrics(base_sun, m_full, masks), pain=qh.pain_scorecard(base_sun)),
        H_SPK_plus_05_ALL7=dict(perf=pt.full_metrics(h_spk + 0.5 * base_all7, m_full, masks), pain=qh.pain_scorecard(h_spk + 0.5 * base_all7)),
        H_SPK_plus_05_SUN=dict(perf=pt.full_metrics(h_spk + 0.5 * base_sun, m_full, masks), pain=qh.pain_scorecard(h_spk + 0.5 * base_sun)),
    )

    var_out = {}
    daily_cols = {"ALL7_base": base_all7, "SUN_base": base_sun}

    for name, fam, rule in RULES:
        v_all7, v_sun, vst = run_rule(cohorts, ohlc, f_hold, idx_all, rule, tp_cost=MAKER_TP)
        v_all7_tk, _, _ = run_rule(cohorts, ohlc, f_hold, idx_all, rule, tp_cost=TAKER)
        daily_cols[f"ALL7_{name}"] = v_all7
        daily_cols[f"SUN_{name}"] = v_sun

        pg = overlay_paired_gain(base_all7, v_all7)
        pg_sun = overlay_paired_gain(base_sun, v_sun)
        period_gains = {k: round(rc.sharpe(v_all7[mk]) - rc.sharpe(base_all7[mk]), 3) for k, mk in masks.items()}
        v_vol = v_all7.std()
        v_eq = v_all7 * (b_vol / v_vol) if v_vol > 0 else v_all7
        eq_dd = pt.full_metrics(v_eq, m_full, masks)["max_dd_pct"]
        diff = v_all7 - base_all7
        top5 = diff.nlargest(5).index
        keep = ~idx_all.isin(top5)
        gain_ex5 = round(float(rc.sharpe(v_all7[keep]) - rc.sharpe(base_all7[keep])), 3)
        tk_gain = round(float(rc.sharpe(v_all7_tk) - rc.sharpe(base_all7_tk)), 3)

        var_out[name] = dict(
            family=fam,
            rule=rule,
            stats=vst,
            ALL7=dict(perf=pt.full_metrics(v_all7, m_full, masks), pain=qh.pain_scorecard(v_all7)),
            SUN=dict(perf=pt.full_metrics(v_sun, m_full, masks), pain=qh.pain_scorecard(v_sun),
                     gain=round(pg_sun["sharpe"]["gain"], 3), p=round(pg_sun["sharpe"]["p_gain_le_0"], 4)),
            paired=dict(gain=round(pg["sharpe"]["gain"], 3), p=round(pg["sharpe"]["p_gain_le_0"], 4)),
            period_gains=period_gains,
            taker_sharpe=round(rc.sharpe(v_all7_tk), 2),
            taker_gain=tk_gain,
            equal_vol_dd_pct=eq_dd,
            dd_delta_vs_base=round(eq_dd - base_dd, 1),
            gain_ex_best5=gain_ex5,
            H_SPK_plus_05_ALL7=dict(perf=pt.full_metrics(h_spk + 0.5 * v_all7, m_full, masks), pain=qh.pain_scorecard(h_spk + 0.5 * v_all7)),
            H_SPK_plus_05_SUN=dict(perf=pt.full_metrics(h_spk + 0.5 * v_sun, m_full, masks), pain=qh.pain_scorecard(h_spk + 0.5 * v_sun)),
        )

    by_fam = {}
    for name, r in var_out.items():
        by_fam.setdefault(r["family"], []).append(name)
    for fam, names in by_fam.items():
        qs = pt.bh_adjust([var_out[n]["paired"]["p"] for n in names])
        for n, qv in zip(names, qs):
            r = var_out[n]
            r["q"] = round(qv, 4)
            r["gates"] = dict(
                p=r["paired"]["p"] <= 0.10,
                q=qv <= 0.20,
                periods=min(r["period_gains"]["half1"], r["period_gains"]["half2"], r["period_gains"]["test"]) >= 0.0,
                eq_dd=r["dd_delta_vs_base"] >= -3.0,
                taker=r["taker_gain"] > 0.0,
                ex5=r["gain_ex_best5"] > 0.0,
            )
            r["status"] = "PAPER-IZLEME" if all(r["gates"].values()) else "RED"

    res = dict(
        schema_version="xsm_quant_harvest_v1",
        plan=PLAN,
        parity=dict(leg_max_abs_diff=max_par),
        references=refs,
        variants=var_out,
    )
    out = Path(out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "xsm_quant_harvest.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame(daily_cols).to_csv(raw / "xsm_quant_harvest_daily.csv")

    if ledger:
        commit, dirty = _git()
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        for name, r in var_out.items():
            append_ledger(LEDGER, dict(
                at=at,
                name=name,
                family=r["family"],
                source="xsm_binance_669",
                plan=PLAN,
                code_sha=code_sha + name[:4],
                commit=commit,
                tool_dirty=dirty,
                hold=7,
                posthoc=True,
                trades=r["stats"]["tp_fills"],
                sharpe=r["ALL7"]["perf"]["sharpe"],
                p=r["paired"]["p"],
                q=r["q"],
                status=r["status"],
                delta_sharpe=r["paired"]["gain"],
                periods=r["period_gains"],
            ))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    res = run(out=Path(a.out), ledger=not a.no_ledger)
    print(json.dumps(dict(
        parity=res["parity"],
        references={k: dict(sh=v["perf"]["sharpe"], tot=v["perf"]["total_pct"], dd=v["perf"]["max_dd_pct"],
                            ulcer=v["pain"]["ulcer"], pos_wk=v["pain"]["pos_wk_pct"], pos_mo=v["pain"]["pos_mo_pct"],
                            per=v["perf"]["periods"]) for k, v in res["references"].items()},
        variants={k: dict(
            status=v["status"],
            stats=v["stats"],
            ALL7=dict(sh=v["ALL7"]["perf"]["sharpe"], tot=v["ALL7"]["perf"]["total_pct"], dd=v["ALL7"]["perf"]["max_dd_pct"],
                      ulcer=v["ALL7"]["pain"]["ulcer"], pos_wk=v["ALL7"]["pain"]["pos_wk_pct"], pos_mo=v["ALL7"]["pain"]["pos_mo_pct"],
                      worst_day=v["ALL7"]["perf"]["worst_day_pct"], d=v["paired"]["gain"], p=v["paired"]["p"], q=v["q"],
                      tk_d=v["taker_gain"], ex5=v["gain_ex_best5"], eq_dd_d=v["dd_delta_vs_base"], per=v["period_gains"]),
            SUN=dict(sh=v["SUN"]["perf"]["sharpe"], tot=v["SUN"]["perf"]["total_pct"], dd=v["SUN"]["perf"]["max_dd_pct"],
                     ulcer=v["SUN"]["pain"]["ulcer"], pos_mo=v["SUN"]["pain"]["pos_mo_pct"], d=v["SUN"]["gain"], p=v["SUN"]["p"]),
            H_plus_05_SUN=dict(sh=v["H_SPK_plus_05_SUN"]["perf"]["sharpe"], dd=v["H_SPK_plus_05_SUN"]["perf"]["max_dd_pct"],
                               ulcer=v["H_SPK_plus_05_SUN"]["pain"]["ulcer"], pos_wk=v["H_SPK_plus_05_SUN"]["pain"]["pos_wk_pct"],
                               pos_mo=v["H_SPK_plus_05_SUN"]["pain"]["pos_mo_pct"]),
        ) for k, v in res["variants"].items()},
    ), indent=2))


if __name__ == "__main__":
    main()
