"""CROWD-F1 / G / H separated entry/exit study: Limit TP, vol-scaled climax TP, ladder TP, and single-day spike TP.

Plan: analysis/reports/f1_climax_exits_20261206/PLAN_f1_climax_exits.md
8 fixed variants across 3 pre-registered families (hourly MTM + real funding + 00 UTC re-entry):
  Family A (tp_reenter_v1):     EP_TP_12, EP_TP_15
  Family B (vol_tp_reenter_v1): EP_VOL_3S, EP_VOL_4S, EP_LADDER_VOL
  Family C (day_spike_tp_v1):   DAY_SPIKE_20S, DAY_SPIKE_25S, DAY_SPIKE_30S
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
import f1_profit_taking as pt  # noqa: E402
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/f1_climax_exits_20261206/PLAN_f1_climax_exits.md"
OUT = ROOT / "analysis/reports/f1_climax_exits_20261206"
COINS = ("BTC", "ETH", "SOL")
MAKER_SIDE = pt.MAKER_SIDE
TAKER_SIDE = pt.TAKER_SIDE

RULES = (
    ("EP_TP_12",      "tp_reenter_v1",     dict(kind="EP_TP", tp=0.12)),
    ("EP_TP_15",      "tp_reenter_v1",     dict(kind="EP_TP", tp=0.15)),
    ("EP_VOL_3S",     "vol_tp_reenter_v1", dict(kind="EP_VOL", mult=3.0, lo=0.06, hi=0.30)),
    ("EP_VOL_4S",     "vol_tp_reenter_v1", dict(kind="EP_VOL", mult=4.0, lo=0.08, hi=0.40)),
    ("EP_LADDER_VOL", "vol_tp_reenter_v1", dict(kind="EP_LADDER", m1=2.5, lo1=0.05, hi1=0.25, m2=4.0, lo2=0.08, hi2=0.40)),
    ("DAY_SPIKE_20S", "day_spike_tp_v1",   dict(kind="DAY_SPIKE", mult=2.0, lo=0.04, hi=0.25)),
    ("DAY_SPIKE_25S", "day_spike_tp_v1",   dict(kind="DAY_SPIKE", mult=2.5, lo=0.05, hi=0.30)),
    ("DAY_SPIKE_30S", "day_spike_tp_v1",   dict(kind="DAY_SPIKE", mult=3.0, lo=0.06, hi=0.35)),
)


def simulate_coin_climax(
    ohlc: pd.DataFrame,
    fund_h: pd.Series,
    w_daily: pd.Series,
    rule: dict | None,
    cost_side: float = MAKER_SIDE,
):
    """Strictly causal hourly MTM + real funding simulation with resting LIMIT TP exits and 00 UTC re-entry.

    - Causal sigma_60: trailing 60-day daily close-to-close return std known at d0 00:00 UTC (min 30, fallback 0.04).
    - Conservative limit fills: exact tp_px (no gap-improvement bonus), maker cost_side.
    - When rule is None, matches f1_profit_taking.simulate_coin_pt(..., None) bit-for-bit (0.0 diff).
    """
    grid = ohlc.index
    days = w_daily.index
    c_day = ohlc["close"].reindex(days)
    sig60 = c_day.pct_change(fill_method=None).rolling(60, min_periods=30).std().fillna(0.04).to_numpy(dtype=float)

    w_arr = w_daily.to_numpy(dtype=float)
    h_a = ohlc["high"].to_numpy(dtype=float)
    l_a = ohlc["low"].to_numpy(dtype=float)
    c_a = ohlc["close"].to_numpy(dtype=float)
    f_a = fund_h.reindex(grid).fillna(0.0).to_numpy(dtype=float)

    day_to_pos = {dt: i for i, dt in enumerate(grid)}
    daily_net = np.zeros(len(days), dtype=float)
    kind = None if rule is None else rule["kind"]

    cur_w = 0.0
    pos_side = 0.0
    entry_px = np.nan
    tp1_px = np.nan
    tp2_px = np.nan
    step1_done = False
    n_fills = 0
    cur_hold = 0
    max_hold = 0
    holds = []

    for di, d0 in enumerate(days):
        if d0 not in day_to_pos:
            continue
        idx0 = day_to_pos[d0]
        c0 = c_a[idx0]
        if not np.isfinite(c0) or c0 <= 0:
            continue
        tw = w_arr[di]
        ts = float(np.sign(tw))
        s60 = float(sig60[di]) if np.isfinite(sig60[di]) and sig60[di] > 0 else 0.04

        if ts == 0.0:
            if pos_side != 0.0:
                holds.append(cur_hold)
            pos_side = 0.0
            entry_px = np.nan
            tp1_px = np.nan
            tp2_px = np.nan
            step1_done = False
            cur_hold = 0
            eff = 0.0
        elif ts != pos_side:
            # Fresh entry (from flat after prior TP/flat, or sign flip)
            if pos_side != 0.0:
                holds.append(cur_hold)
            pos_side = ts
            entry_px = c0
            step1_done = False
            cur_hold = 1
            max_hold = max(max_hold, cur_hold)
            if kind == "EP_TP":
                tp1_px = entry_px * (1.0 + pos_side * rule["tp"])
            elif kind == "EP_VOL":
                dist = float(np.clip(rule["mult"] * s60, rule["lo"], rule["hi"]))
                tp1_px = entry_px * (1.0 + pos_side * dist)
            elif kind == "EP_LADDER":
                d1 = float(np.clip(rule["m1"] * s60, rule["lo1"], rule["hi1"]))
                d2 = float(np.clip(rule["m2"] * s60, rule["lo2"], rule["hi2"]))
                tp1_px = entry_px * (1.0 + pos_side * d1)
                tp2_px = entry_px * (1.0 + pos_side * d2)
            eff = tw
        else:
            cur_hold += 1
            max_hold = max(max_hold, cur_hold)
            eff = tw

        # For DAY_SPIKE, the climax target resets every 00:00 UTC relative to TODAY's open close c0
        day_tp = np.nan
        if kind == "DAY_SPIKE" and pos_side != 0.0:
            dist = float(np.clip(rule["mult"] * s60, rule["lo"], rule["hi"]))
            day_tp = c0 * (1.0 + pos_side * dist)

        pnl = -abs(eff - cur_w) * cost_side
        cur_w = eff
        pc = c0

        for step in range(1, 25):
            hi = idx0 + step
            if hi >= len(grid):
                break
            hh, lh, ch = h_a[hi], l_a[hi], c_a[hi]
            if cur_w == 0.0:
                pc = ch
                continue
            if not np.isfinite(ch) or not np.isfinite(pc) or pc <= 0:
                continue

            if kind in ("EP_TP", "EP_VOL"):
                hit = (cur_w > 0 and hh >= tp1_px) or (cur_w < 0 and lh <= tp1_px)
                if hit:
                    pnl += cur_w * (tp1_px / pc - 1.0) - cur_w * f_a[hi] - abs(cur_w) * cost_side
                    cur_w = 0.0
                    holds.append(cur_hold)
                    pos_side = 0.0
                    entry_px = np.nan
                    tp1_px = np.nan
                    cur_hold = 0
                    n_fills += 1
                else:
                    pnl += cur_w * (ch / pc - 1.0) - cur_w * f_a[hi]

            elif kind == "DAY_SPIKE":
                hit = np.isfinite(day_tp) and ((cur_w > 0 and hh >= day_tp) or (cur_w < 0 and lh <= day_tp))
                if hit:
                    pnl += cur_w * (day_tp / pc - 1.0) - cur_w * f_a[hi] - abs(cur_w) * cost_side
                    cur_w = 0.0
                    holds.append(cur_hold)
                    pos_side = 0.0
                    entry_px = np.nan
                    cur_hold = 0
                    n_fills += 1
                else:
                    pnl += cur_w * (ch / pc - 1.0) - cur_w * f_a[hi]

            elif kind == "EP_LADDER":
                # Two resting limit TPs: 50% at tp1_px, remaining 50% at tp2_px (both can fill on a mega-wick bar)
                hit1 = (not step1_done) and ((cur_w > 0 and hh >= tp1_px) or (cur_w < 0 and lh <= tp1_px))
                hit2 = (cur_w > 0 and hh >= tp2_px) or (cur_w < 0 and lh <= tp2_px)
                if hit1 and hit2:
                    w1 = cur_w * 0.5
                    w2 = cur_w - w1
                    pnl += w1 * (tp1_px / pc - 1.0) + w2 * (tp2_px / pc - 1.0) - cur_w * f_a[hi] - abs(cur_w) * cost_side
                    cur_w = 0.0
                    holds.append(cur_hold)
                    pos_side = 0.0
                    entry_px = np.nan
                    tp1_px = np.nan
                    tp2_px = np.nan
                    step1_done = False
                    cur_hold = 0
                    n_fills += 2
                elif hit1:
                    w1 = cur_w * 0.5
                    w2 = cur_w - w1
                    pnl += w1 * (tp1_px / pc - 1.0) + w2 * (ch / pc - 1.0) - cur_w * f_a[hi] - abs(w1) * cost_side
                    cur_w = w2
                    step1_done = True
                    n_fills += 1
                elif step1_done and hit2:
                    pnl += cur_w * (tp2_px / pc - 1.0) - cur_w * f_a[hi] - abs(cur_w) * cost_side
                    cur_w = 0.0
                    holds.append(cur_hold)
                    pos_side = 0.0
                    entry_px = np.nan
                    tp1_px = np.nan
                    tp2_px = np.nan
                    step1_done = False
                    cur_hold = 0
                    n_fills += 1
                else:
                    pnl += cur_w * (ch / pc - 1.0) - cur_w * f_a[hi]

            else:
                pnl += cur_w * (ch / pc - 1.0) - cur_w * f_a[hi]

            pc = ch

        daily_net[di] = pnl

    return pd.Series(daily_net, index=days), dict(
        fills=n_fills,
        max_hold=max_hold,
        avg_hold=round(float(np.mean(holds)), 1) if holds else 0.0,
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

    # Exact 0.0 parity check vs f1_profit_taking.simulate_coin_pt(..., None)
    par_diffs = []
    for s in COINS:
        s1, _ = simulate_coin_climax(ohlc_maj[s], fund_maj[s], w_f1[s], None, cost_side=MAKER_SIDE)
        s2, _ = pt.simulate_coin_pt(ohlc_maj[s], fund_maj[s], w_f1[s], None, cost_side=MAKER_SIDE)
        par_diffs.append(float((s1 - s2).abs().max()))
    max_par = max(par_diffs)
    assert max_par < 1e-12, f"Climax parity broken: {max_par}"

    m_full = (days >= rc.SEL0) & (days < rc.END)
    masks = dict(
        half1=m_full & (days < rc.HALF),
        half2=m_full & (days >= rc.HALF) & (days < rc.SEL1),
        test=m_full & (days >= rc.SEL1),
        last3m=m_full & (days >= rc.L3),
    )

    def run_suite(W_map, rule, cost_side):
        parts, per, tot_fills, max_h, avg_hs = [], {}, 0, 0, []
        for s in COINS:
            ser, st = simulate_coin_climax(ohlc_maj[s], fund_maj[s], W_map[s], rule, cost_side=cost_side)
            per[s] = ser
            parts.append(ser)
            tot_fills += st["fills"]
            max_h = max(max_h, st["max_hold"])
            avg_hs.append(st["avg_hold"])
        return pd.concat(parts, axis=1).sum(axis=1), per, dict(fills=tot_fills, max_hold=max_h, avg_hold=round(float(np.mean(avg_hs)), 1))

    base_f1, base_per, base_st = run_suite(w_f1, None, MAKER_SIDE)
    base_f1_tk, _, _ = run_suite(w_f1, None, TAKER_SIDE)
    base_g, base_g_per, _ = run_suite(w_g, None, MAKER_SIDE)
    base_h, base_h_per, _ = run_suite(w_h, None, MAKER_SIDE)

    X_sleeves = rc.sleeves()
    b_vol = base_f1[m_full].std()
    base_dd = pt.full_metrics(base_f1, m_full, masks)["max_dd_pct"]

    refs = dict(
        F1=dict(perf=pt.full_metrics(base_f1, m_full, masks), taker_sharpe=round(rc.sharpe(base_f1_tk[m_full]), 2), stats=base_st),
        G=dict(perf=pt.full_metrics(base_g, m_full, masks)),
        H=dict(perf=pt.full_metrics(base_h, m_full, masks), SOL=pt.full_metrics(base_h_per["SOL"] * 3.0, m_full, masks)),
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
            taker_sharpe=round(rc.sharpe(vf1_tk[m_full]), 2),
            taker_gain=tk_gain,
            paired=dict(gain=round(pg["sharpe"]["gain"], 3), p=round(pg["sharpe"]["p_gain_le_0"], 4)),
            period_gains=period_gains,
            equal_vol_dd_pct=eq_dd,
            dd_delta_vs_base=round(eq_dd - base_dd, 1),
            gain_ex_best5=gain_ex5,
            on_G=dict(perf=pt.full_metrics(vg, m_full, masks), gain=round(pg_g["sharpe"]["gain"], 3), p=round(pg_g["sharpe"]["p_gain_le_0"], 4)),
            on_H=dict(perf=pt.full_metrics(vh, m_full, masks), gain=round(pg_h["sharpe"]["gain"], 3), p=round(pg_h["sharpe"]["p_gain_le_0"], 4)),
            SOL_H=pt.full_metrics(vh_per["SOL"] * 3.0, m_full, masks),
            per_coin={s: dict(sh=round(rc.sharpe(vper[s][m_full]), 2), delta=round(rc.sharpe(vper[s][m_full]) - rc.sharpe(base_per[s][m_full]), 3)) for s in COINS},
            portfolio_contrib=dict(
                corr_F1=contrib["corr"]["CROWD_F1"],
                portfolio_delta_sel=round(port_add["with_candidate"][0] - port_add["base"][0], 3),
                portfolio_delta_test=round(port_add["with_candidate"][1] - port_add["base"][1], 3),
            ),
        )

    # Family-level BH q & acceptance gates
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

    # 13 unseen altcoins transfer control (hourly OHLC + real funding, taker)
    alt_transfer = {}
    for s in ca.ALTS:
        ohlc_a = pt.load_ohlc_1h(s, L.grid)
        fund_a = L.fr[s]["fund_hourly"]
        w_a = rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0)
        r0, _ = simulate_coin_climax(ohlc_a, fund_a, w_a, None, cost_side=TAKER_SIDE)
        alt_transfer[s] = {"F1": round(rc.sharpe(r0[m_full]), 2)}
        for name, _, rule in RULES:
            rv, _ = simulate_coin_climax(ohlc_a, fund_a, w_a, rule, cost_side=TAKER_SIDE)
            alt_transfer[s][name] = round(rc.sharpe(rv[m_full]), 2)

    alt_summary = {}
    for name, _, _ in RULES:
        diffs = [alt_transfer[s][name] - alt_transfer[s]["F1"] for s in ca.ALTS if np.isfinite(alt_transfer[s][name]) and np.isfinite(alt_transfer[s]["F1"])]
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
        schema_version="f1_climax_exits_v1",
        plan=PLAN,
        parity=dict(hourly_mtm_max_abs_diff=max_par),
        references=refs,
        variants=var_out,
        alt13_transfer=dict(summary=alt_summary, per_coin=alt_transfer),
    )

    out = Path(out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "f1_climax_exits.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame(daily_cols).loc[m_full].to_csv(raw / "f1_climax_exits_daily.csv")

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
                trades=r["stats"]["fills"],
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
        references=res["references"],
        variants={k: {
            "status": v["status"],
            "flags": v.get("flags", []),
            "stats": v["stats"],
            "F1": dict(sh=v["perf"]["sharpe"], tot=v["perf"]["total_pct"], dd=v["perf"]["max_dd_pct"], uw=v["perf"]["underwater_days"], pos_mo=v["perf"]["pos_month_pct"], d=v["paired"]["gain"], p=v["paired"]["p"], q=v["q"], tk_d=v["taker_gain"], ex5=v["gain_ex_best5"], per=v["period_gains"]),
            "G": dict(sh=v["on_G"]["perf"]["sharpe"], tot=v["on_G"]["perf"]["total_pct"], dd=v["on_G"]["perf"]["max_dd_pct"], d=v["on_G"]["gain"], p=v["on_G"]["p"]),
            "H": dict(sh=v["on_H"]["perf"]["sharpe"], tot=v["on_H"]["perf"]["total_pct"], dd=v["on_H"]["perf"]["max_dd_pct"], d=v["on_H"]["gain"], p=v["on_H"]["p"]),
            "SOL_H": dict(sh=v["SOL_H"]["sharpe"], tot=v["SOL_H"]["total_pct"], dd=v["SOL_H"]["max_dd_pct"]),
            "coins": v["per_coin"],
            "alts": res["alt13_transfer"]["summary"][k],
        } for k, v in res["variants"].items()},
    ), indent=2))


if __name__ == "__main__":
    main()
