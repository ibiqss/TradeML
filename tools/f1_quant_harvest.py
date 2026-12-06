"""CROWD-F1 / G / H quant profit-harvesting study: close-exhaustion counter-alpha + capped fast vol brake.

Plan: analysis/reports/f1_quant_harvest_20261206/PLAN_f1_quant_harvest.md
6 fixed pre-registered variants across 3 families (strictly causal, hourly MTM + real funding):
  Family 1 (climax_close_counter_v1): CLIMAX_CLOSE_HALF, CLIMAX_CLOSE_FLAT
  Family 2 (fast_vol_cap_v1):         VOLCAP_10D, VOLCAP_5D
  Family 3 (quant_harvest_combo_v1):  SPIKE30_VOLCAP10, CLIMAX_VOLCAP10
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
import f1_climax_exits as ce  # noqa: E402
import f1_profit_taking as pt  # noqa: E402
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/f1_quant_harvest_20261206/PLAN_f1_quant_harvest.md"
OUT = ROOT / "analysis/reports/f1_quant_harvest_20261206"
COINS = ("BTC", "ETH", "SOL")
MAKER_SIDE = pt.MAKER_SIDE
TAKER_SIDE = pt.TAKER_SIDE

RULES = (
    ("CLIMAX_CLOSE_HALF", "climax_close_counter_v1", dict(climax_mult=0.5, vol_win=None, spike=None)),
    ("CLIMAX_CLOSE_FLAT", "climax_close_counter_v1", dict(climax_mult=0.0, vol_win=None, spike=None)),
    ("VOLCAP_10D",        "fast_vol_cap_v1",         dict(climax_mult=None, vol_win=10, vol_thr=1.50, vol_floor=0.35, spike=None)),
    ("VOLCAP_5D",         "fast_vol_cap_v1",         dict(climax_mult=None, vol_win=5,  vol_thr=1.60, vol_floor=0.35, spike=None)),
    ("SPIKE30_VOLCAP10",  "quant_harvest_combo_v1",  dict(climax_mult=None, vol_win=10, vol_thr=1.50, vol_floor=0.35, spike=dict(kind="DAY_SPIKE", mult=3.0, lo=0.06, hi=0.35))),
    ("CLIMAX_VOLCAP10",   "quant_harvest_combo_v1",  dict(climax_mult=0.5,  vol_win=10, vol_thr=1.50, vol_floor=0.35, spike=None)),
)


def compute_causal_modifiers(ohlc: pd.DataFrame, w_daily: pd.Series, rule: dict | None):
    """Return strictly causal daily weight series modified at d0 00:00 UTC using ONLY data <= d0."""
    if rule is None:
        return w_daily.copy(), dict(climax_days=0, volcap_days=0)

    days = w_daily.index
    c_day = ohlc["close"].reindex(days)
    ret1 = c_day.pct_change(fill_method=None)
    sig60 = ret1.rolling(60, min_periods=30).std().fillna(0.04)
    sig10 = ret1.rolling(10, min_periods=7).std()
    sig5 = ret1.rolling(5, min_periods=4).std()

    c_arr = c_day.to_numpy(dtype=float)
    s60_arr = sig60.to_numpy(dtype=float)
    s10_arr = sig10.to_numpy(dtype=float)
    s5_arr = sig5.to_numpy(dtype=float)
    w_arr = w_daily.to_numpy(dtype=float).copy()

    grid = ohlc.index
    day_pos = {dt: i for i, dt in enumerate(grid)}
    h_a = ohlc["high"].to_numpy(dtype=float)
    l_a = ohlc["low"].to_numpy(dtype=float)

    climax_mult = rule.get("climax_mult")
    vol_win = rule.get("vol_win")
    vol_thr = rule.get("vol_thr", 1.50)
    vol_floor = rule.get("vol_floor", 0.35)

    n_climax = 0
    n_volcap = 0

    for i, d0 in enumerate(days):
        tw = w_arr[i]
        if tw == 0.0:
            continue
        side = 1.0 if tw > 0 else -1.0
        s60 = s60_arr[i] if np.isfinite(s60_arr[i]) and s60_arr[i] > 0 else 0.04
        mult = 1.0

        # 1) Close-exhaustion counter-alpha: strictly uses previous 24h ending at d0 00:00 UTC
        if climax_mult is not None and i >= 1 and d0 in day_pos:
            idx0 = day_pos[d0]
            c0 = c_arr[i]
            prev_c = c_arr[i - 1]
            if idx0 >= 24 and np.isfinite(c0) and c0 > 0 and np.isfinite(prev_c) and prev_c > 0:
                st1 = side * (c0 / prev_c - 1.0) / s60
                h24 = float(np.nanmax(h_a[idx0 - 23 : idx0 + 1]))
                l24 = float(np.nanmin(l_a[idx0 - 23 : idx0 + 1]))
                if side > 0:
                    fav_ext = (h24 / prev_c - 1.0) / s60
                    snap = (h24 / c0 - 1.0) / s60
                else:
                    fav_ext = (1.0 - l24 / prev_c) / s60
                    snap = (c0 / l24 - 1.0) / s60
                is_climax = (fav_ext >= 2.0 and snap < 0.5) or (st1 >= 2.5)
                if is_climax:
                    mult *= climax_mult
                    n_climax += 1

        # 2) Capped fast coin volatility brake: strictly uses returns up to d0 00:00 UTC
        if vol_win is not None:
            s_fast = s10_arr[i] if vol_win == 10 else s5_arr[i]
            if np.isfinite(s_fast) and s_fast > 0:
                vr = s_fast / s60
                if vr > vol_thr:
                    vc = float(np.clip(vol_thr / vr, vol_floor, 1.0))
                    mult *= vc
                    n_volcap += 1

        w_arr[i] = tw * mult

    return pd.Series(w_arr, index=days), dict(climax_days=n_climax, volcap_days=n_volcap)


def simulate_coin_harvest(
    ohlc: pd.DataFrame,
    fund_h: pd.Series,
    w_daily: pd.Series,
    rule: dict | None,
    cost_side: float = MAKER_SIDE,
):
    """Apply strictly causal daily modifiers + optional intraday DAY_SPIKE_30S via exact climax engine."""
    w_mod, mod_st = compute_causal_modifiers(ohlc, w_daily, rule)
    spike_rule = None if rule is None else rule.get("spike")
    ser, st = ce.simulate_coin_climax(ohlc, fund_h, w_mod, spike_rule, cost_side=cost_side)
    st.update(mod_st)
    return ser, st


def pain_scorecard(daily_ret: pd.Series):
    x = daily_ret.dropna()
    eq = (1.0 + x).cumprod()
    path = np.r_[1.0, eq.to_numpy()]
    peak = np.maximum.accumulate(path)
    dd = path / peak - 1.0
    ulcer = float(np.sqrt(np.mean((dd[1:] * 100.0) ** 2)))
    uw_pct = float((dd[1:] < -0.005).mean() * 100.0)
    max_uw, cur = 0, 0
    for v in dd[1:]:
        if v < 0:
            cur += 1
            max_uw = max(max_uw, cur)
        else:
            cur = 0
    idx = x.index.tz_convert(None) if x.index.tz is not None else x.index
    wk = pd.Series(x.to_numpy(), index=idx).groupby(idx.to_period("W")).apply(lambda r: (1 + r).prod() - 1)
    mo = pd.Series(x.to_numpy(), index=idx).groupby(idx.to_period("M")).apply(lambda r: (1 + r).prod() - 1)
    return dict(
        ulcer=round(ulcer, 2),
        uw_days_pct=round(uw_pct, 1),
        max_uw_days=int(max_uw),
        pos_wk_pct=round(float((wk > 0).mean() * 100.0), 1),
        pos_mo_pct=round(float((mo > 0).mean() * 100.0), 1),
        worst_mo_pct=round(float(mo.min() * 100.0), 1),
    )


def run(out=OUT, ledger=True):
    import crowd_context_all as ca
    import f1_fees as ff
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain

    rc.use_costs()
    L = rc.lab()
    days = L.days

    A = rc.crowd(0.5)
    sel_A = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    dvt = (sel_A.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2.0).fillna(1.0).reindex(days).fillna(1.0)
    fee = ff.fee_mult(days)

    ohlc_maj = {s: pt.load_ohlc_1h(s, L.grid) for s in COINS}
    fund_maj = {s: L.fr[s]["fund_hourly"] for s in COINS}
    w_f1 = {s: rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0) / 3.0 for s in COINS}
    w_g = {s: w_f1[s] * dvt for s in COINS}
    w_h = {s: w_f1[s] * dvt * fee for s in COINS}

    # Exact 0.0 parity check vs f1_climax_exits.simulate_coin_climax(..., None)
    par_diffs = []
    for s in COINS:
        s1, _ = simulate_coin_harvest(ohlc_maj[s], fund_maj[s], w_f1[s], None, cost_side=MAKER_SIDE)
        s2, _ = ce.simulate_coin_climax(ohlc_maj[s], fund_maj[s], w_f1[s], None, cost_side=MAKER_SIDE)
        par_diffs.append(float((s1 - s2).abs().max()))
    max_par = max(par_diffs)
    assert max_par < 1e-12, f"Harvest parity broken: {max_par}"

    m_full = (days >= rc.SEL0) & (days < rc.END)
    masks = dict(
        half1=m_full & (days < rc.HALF),
        half2=m_full & (days >= rc.HALF) & (days < rc.SEL1),
        test=m_full & (days >= rc.SEL1),
        last3m=m_full & (days >= rc.L3),
    )

    def run_suite(W_map, rule, cost_side):
        parts, per = [], {}
        tot_fills = tot_climax = tot_volcap = 0
        for s in COINS:
            ser, st = simulate_coin_harvest(ohlc_maj[s], fund_maj[s], W_map[s], rule, cost_side=cost_side)
            per[s] = ser
            parts.append(ser)
            tot_fills += st["fills"]
            tot_climax += st["climax_days"]
            tot_volcap += st["volcap_days"]
        return pd.concat(parts, axis=1).sum(axis=1), per, dict(
            fills=tot_fills, climax_days=tot_climax, volcap_days=tot_volcap,
            total_events=tot_fills + tot_climax + tot_volcap,
        )

    base_f1, base_per, base_st = run_suite(w_f1, None, MAKER_SIDE)
    base_f1_tk, _, _ = run_suite(w_f1, None, TAKER_SIDE)
    base_g, _, _ = run_suite(w_g, None, MAKER_SIDE)
    base_h, base_h_per, _ = run_suite(w_h, None, MAKER_SIDE)

    X_sleeves = rc.sleeves()
    b_vol = base_f1[m_full].std()
    base_dd = pt.full_metrics(base_f1, m_full, masks)["max_dd_pct"]

    refs = dict(
        F1=dict(perf=pt.full_metrics(base_f1, m_full, masks), pain=pain_scorecard(base_f1[m_full]), taker_sharpe=round(rc.sharpe(base_f1_tk[m_full]), 2)),
        G=dict(perf=pt.full_metrics(base_g, m_full, masks), pain=pain_scorecard(base_g[m_full])),
        H=dict(perf=pt.full_metrics(base_h, m_full, masks), pain=pain_scorecard(base_h[m_full]),
               SOL=pt.full_metrics(base_h_per["SOL"] * 3.0, m_full, masks),
               SOL_pain=pain_scorecard((base_h_per["SOL"] * 3.0)[m_full])),
    )

    var_out = {}
    daily_cols = {"F1_base": base_f1, "G_base": base_g, "H_base": base_h}

    for name, fam, rule in RULES:
        vf1, vper, vst = run_suite(w_f1, rule, MAKER_SIDE)
        vf1_tk, _, _ = run_suite(w_f1, rule, TAKER_SIDE)
        vg, _, _ = run_suite(w_g, rule, MAKER_SIDE)
        vh, vh_per, _ = run_suite(w_h, rule, MAKER_SIDE)
        daily_cols[f"F1_{name}"] = vf1
        daily_cols[f"H_{name}"] = vh

        pg = overlay_paired_gain(base_f1[m_full], vf1[m_full])
        pg_g = overlay_paired_gain(base_g[m_full], vg[m_full])
        pg_h = overlay_paired_gain(base_h[m_full], vh[m_full])
        period_gains = {k: round(rc.sharpe(vf1[mk]) - rc.sharpe(base_f1[mk]), 3) for k, mk in masks.items()}
        v_vol = vf1[m_full].std()
        v_eq = vf1 * (b_vol / v_vol) if v_vol > 0 else vf1
        eq_dd = pt.full_metrics(v_eq, m_full, masks)["max_dd_pct"]
        diff = (vf1 - base_f1)[m_full]
        top5 = diff.nlargest(5).index
        keep = m_full & ~days.isin(top5)
        gain_ex5 = round(float(rc.sharpe(vf1[keep]) - rc.sharpe(base_f1[keep])), 3)
        tk_gain = round(float(rc.sharpe(vf1_tk[m_full]) - rc.sharpe(base_f1_tk[m_full])), 3)
        contrib = rc.contribution(vf1, X_sleeves)
        port_add = contrib["add"]["CROWD_F1+K2C4+TREND_LONG"]

        var_out[name] = dict(
            family=fam,
            rule=rule,
            stats=vst,
            perf=pt.full_metrics(vf1, m_full, masks),
            pain=pain_scorecard(vf1[m_full]),
            taker_sharpe=round(rc.sharpe(vf1_tk[m_full]), 2),
            taker_gain=tk_gain,
            paired=dict(gain=round(pg["sharpe"]["gain"], 3), p=round(pg["sharpe"]["p_gain_le_0"], 4)),
            period_gains=period_gains,
            equal_vol_dd_pct=eq_dd,
            dd_delta_vs_base=round(eq_dd - base_dd, 1),
            gain_ex_best5=gain_ex5,
            on_G=dict(perf=pt.full_metrics(vg, m_full, masks), pain=pain_scorecard(vg[m_full]),
                      gain=round(pg_g["sharpe"]["gain"], 3), p=round(pg_g["sharpe"]["p_gain_le_0"], 4)),
            on_H=dict(perf=pt.full_metrics(vh, m_full, masks), pain=pain_scorecard(vh[m_full]),
                      gain=round(pg_h["sharpe"]["gain"], 3), p=round(pg_h["sharpe"]["p_gain_le_0"], 4)),
            SOL_H=pt.full_metrics(vh_per["SOL"] * 3.0, m_full, masks),
            SOL_H_pain=pain_scorecard((vh_per["SOL"] * 3.0)[m_full]),
            per_coin={s: dict(sh=round(rc.sharpe(vper[s][m_full]), 2),
                              delta=round(rc.sharpe(vper[s][m_full]) - rc.sharpe(base_per[s][m_full]), 3)) for s in COINS},
            portfolio_contrib=dict(
                corr_F1=contrib["corr"]["CROWD_F1"],
                portfolio_delta_sel=round(port_add["with_candidate"][0] - port_add["base"][0], 3),
                portfolio_delta_test=round(port_add["with_candidate"][1] - port_add["base"][1], 3),
            ),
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

    # 13 unseen altcoins transfer (hourly OHLC + real funding, taker)
    alt_transfer = {}
    for s in ca.ALTS:
        ohlc_a = pt.load_ohlc_1h(s, L.grid)
        fund_a = L.fr[s]["fund_hourly"]
        w_a = rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0)
        r0, _ = simulate_coin_harvest(ohlc_a, fund_a, w_a, None, cost_side=TAKER_SIDE)
        alt_transfer[s] = {"F1": round(rc.sharpe(r0[m_full]), 2)}
        for name, _, rule in RULES:
            rv, _ = simulate_coin_harvest(ohlc_a, fund_a, w_a, rule, cost_side=TAKER_SIDE)
            alt_transfer[s][name] = round(rc.sharpe(rv[m_full]), 2)

    alt_summary = {}
    for name, _, _ in RULES:
        diffs = [alt_transfer[s][name] - alt_transfer[s]["F1"] for s in ca.ALTS
                 if np.isfinite(alt_transfer[s][name]) and np.isfinite(alt_transfer[s]["F1"])]
        alt_summary[name] = dict(
            improved_count=int(sum(d > 0 for d in diffs)),
            total_alts=int(len(diffs)),
            med_delta_sharpe=round(float(np.median(diffs)), 3),
            mean_delta_sharpe=round(float(np.mean(diffs)), 3),
            med_sharpe=round(float(np.median([alt_transfer[s][name] for s in ca.ALTS])), 2),
            base_med_sharpe=round(float(np.median([alt_transfer[s]["F1"] for s in ca.ALTS])), 2),
        )
        if var_out[name]["status"] == "PAPER-IZLEME" and alt_summary[name]["med_delta_sharpe"] < 0:
            var_out[name]["flags"] = ["OVERFIT_RISK_ALTS"]

    res = dict(
        schema_version="f1_quant_harvest_v1",
        plan=PLAN,
        parity=dict(hourly_mtm_max_abs_diff=max_par),
        references=refs,
        variants=var_out,
        alt13_transfer=dict(summary=alt_summary, per_coin=alt_transfer),
    )

    out = Path(out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "f1_quant_harvest.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame(daily_cols).loc[m_full].to_csv(raw / "f1_quant_harvest_daily.csv")

    if ledger:
        commit, dirty = _git()
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        for name, r in var_out.items():
            append_ledger(LEDGER, dict(
                at=at,
                name=name,
                family=r["family"],
                source="crowd_positioning",
                plan=PLAN,
                code_sha=code_sha + name[:4],
                commit=commit,
                tool_dirty=dirty,
                hold=1,
                posthoc=True,
                trades=r["stats"]["total_events"],
                sharpe=r["perf"]["sharpe"],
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
        variants={k: {
            "status": v["status"],
            "flags": v.get("flags", []),
            "stats": v["stats"],
            "F1": dict(sh=v["perf"]["sharpe"], tot=v["perf"]["total_pct"], dd=v["perf"]["max_dd_pct"],
                       ulcer=v["pain"]["ulcer"], pos_wk=v["pain"]["pos_wk_pct"], pos_mo=v["pain"]["pos_mo_pct"],
                       ex20=v["perf"]["ex20_total_pct"], d=v["paired"]["gain"], p=v["paired"]["p"], q=v["q"],
                       tk_d=v["taker_gain"], ex5=v["gain_ex_best5"], eq_dd_d=v["dd_delta_vs_base"], per=v["period_gains"]),
            "G": dict(sh=v["on_G"]["perf"]["sharpe"], tot=v["on_G"]["perf"]["total_pct"], dd=v["on_G"]["perf"]["max_dd_pct"],
                      d=v["on_G"]["gain"], p=v["on_G"]["p"]),
            "H": dict(sh=v["on_H"]["perf"]["sharpe"], tot=v["on_H"]["perf"]["total_pct"], dd=v["on_H"]["perf"]["max_dd_pct"],
                      ulcer=v["on_H"]["pain"]["ulcer"], pos_wk=v["on_H"]["pain"]["pos_wk_pct"], pos_mo=v["on_H"]["pain"]["pos_mo_pct"],
                      ex20=v["on_H"]["perf"]["ex20_total_pct"], d=v["on_H"]["gain"], p=v["on_H"]["p"]),
            "SOL_H": dict(sh=v["SOL_H"]["sharpe"], tot=v["SOL_H"]["total_pct"], dd=v["SOL_H"]["max_dd_pct"],
                          ulcer=v["SOL_H_pain"]["ulcer"], uw=v["SOL_H_pain"]["max_uw_days"], ex20=v["SOL_H"]["ex20_total_pct"]),
            "coins": v["per_coin"],
            "alts": res["alt13_transfer"]["summary"][k],
        } for k, v in res["variants"].items()},
    ), indent=2))


if __name__ == "__main__":
    main()
