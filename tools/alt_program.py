"""Altcoin program: six CROWD-derived rules on 13 alts + fixed equal-risk COMBO, vs P3 (BTC/ETH/SOL).

Plan: analysis/strategy_factory/ideas/alt_program_20261015/PLAN.md (commit 294df844), written before results.
Rules derived from same-history findings -> candidates, not evidence.
Usage: python tools/alt_program.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import crowd_variants as cv  # noqa: E402
import crowd_multicoin as cm  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import combo_context_study as cc  # noqa: E402
from crowd_sizing import pct, mult  # noqa: E402
from research.validation.staged_gates import newey_west_se  # noqa: E402

REF, ALTS = ca.REF, ca.ALTS
SEL, TEST, L3W = cv.SEL, cv.TEST, cv.L3
HOUR = pd.Timedelta(hours=1)
RULES = ("A1", "A2", "A3", "A4", "A5", "A6")


def side_of(z, thr):
    s = np.where(z > thr, -1.0, np.where(z < -thr, 1.0, 0.0))
    s[~np.isfinite(z)] = 0.0
    return s


def build():
    """Frames and daily target weights per rule (A1..A6) plus OWN, BTC and OWN_BR for the 13 alts."""
    grid = pd.date_range(cc.START + HOUR, cc.END, freq="h", tz="UTC")
    frames = {s: ca.ctx_frame(s, grid) for s in REF + ALTS}
    days = grid[grid.hour == 0]
    for s in ALTS:
        frames[s]["bybit_z24"] = cc.z(cv.xex.ratio_series(cm.XBYBIT, "bybit", s, grid)[0]).rolling(24, min_periods=12).mean()
    Z = pd.DataFrame({s: f["z24"].reindex(days) for s, f in frames.items()})
    base = cv.variants()["BASE"]
    btc_w = pd.Series(base(frames["BTC"]), index=grid).reindex(days)
    reg = {s: pd.Series(cv.regime(frames[s]), index=grid).reindex(days) for s in ALTS}

    def size(s, side):
        r = reg[s].to_numpy()
        return side * np.where(side == 0, 0.0, np.where(side * np.nan_to_num(r) > 0, 1.0, 0.5))

    bmult = {}
    for s in ALTS:
        zo = Z[[o for o in Z.columns if o != s]]
        bmult[s] = (pd.Series(mult(pct((zo > .5).where(zo.notna()).mean(axis=1)).fillna(.5)), index=days),
                    pd.Series(mult(pct((zo < -.5).where(zo.notna()).mean(axis=1)).fillna(.5)), index=days))

    def breadth(s, w):
        lm, sm = bmult[s]
        return w * np.where(w < 0, lm, np.where(w > 0, sm, 1.0))  # short trade = crowd long

    # A6 monthly signal choice (alts only, trailing 365 d)
    traits = {s: ce.raw_traits_daily(s) for s in ALTS}
    choice = pd.DataFrame(0, index=days, columns=list(ALTS), dtype=object)
    log6 = {}
    for m0 in pd.date_range(days.min().normalize(), days.max(), freq="MS", tz="UTC"):
        lo = m0 - pd.Timedelta(days=365)
        info = {}
        for s, (vol, oi, lsh) in traits.items():
            h = lsh[(lsh.index >= lo) & (lsh.index < m0)]
            if lsh.index.min() > lo or len(h) < 300 * 24:
                continue
            v, o = vol[(vol.index >= lo) & (vol.index < m0)], oi[(oi.index >= lo) & (oi.index < m0)]
            info[s] = (float(h.diff(24).std()), float((o / v.reindex(o.index)).median()))
        if not info:
            continue
        mv, ov = np.median([x[0] for x in info.values()]), np.median([x[1] for x in info.values()])
        row = {s: ("own" if s in info and info[s][0] >= mv else ("btc" if s in info and info[s][1] <= ov else 0)) for s in ALTS}
        choice.loc[(choice.index >= m0) & (choice.index < m0 + pd.offsets.MonthBegin(1))] = pd.Series(row).to_numpy()
        log6[str(m0.date())] = {k: v for k, v in row.items() if v}

    W = {r: {} for r in RULES}
    for s in ALTS:
        f = frames[s]
        z_own = Z[s].to_numpy()
        s_btc = side_of(frames["BTC"]["z24"].reindex(days).to_numpy(), .5)
        own_base = pd.Series(base(f), index=grid).reindex(days).to_numpy()
        a1 = breadth(s, btc_w.to_numpy())
        W["A1"][s] = a1
        others = Z[[o for o in Z.columns if o != s]].mean(axis=1).to_numpy()
        s2 = side_of(z_own, 1.0)
        agree = (-s2) * others > 0.5  # crowd direction = -side
        W["A2"][s] = size(s, np.where(agree, s2, 0.0))
        s3 = side_of(z_own, 1.0)
        W["A3"][s] = size(s, np.where((s3 != 0) & (s3 == s_btc), s3, 0.0))
        zb = f["bybit_z24"].reindex(days).to_numpy()
        both = ((z_own > .5) & (zb > .5)) | ((z_own < -.5) & (zb < -.5))
        W["A4"][s] = size(s, np.where(both, side_of(z_own, .5), 0.0))
        W["A5"][s] = a1
        ch = choice[s].to_numpy()
        W["A6"][s] = breadth(s, np.where(ch == "own", own_base, np.where(ch == "btc", btc_w.to_numpy(), 0.0)))
        W.setdefault("OWN", {})[s] = own_base
        W.setdefault("BTC", {})[s] = btc_w.to_numpy()
        W.setdefault("OWN_BR", {})[s] = breadth(s, own_base)
    return dict(grid=grid, days=days, frames=frames, W=W, base=base, log6=log6)



def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    b = build()
    grid, days, frames, W, base, log6 = b["grid"], b["days"], b["frames"], b["W"], b["base"], b["log6"]
    vol60 = pd.DataFrame({s: frames[s]["close"].reindex(days).pct_change(fill_method=None).rolling(60, min_periods=30).std() for s in ALTS})
    inv = (1 / vol60)
    inv_coef = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)

    # P3 reference (BTC/ETH/SOL, own CROWD_MA200, taker)
    p3_parts = [ce.coin_book(frames[s], pd.Series(base(frames[s]), index=grid).reindex(days), pd.Series(1 / 3, index=days), "taker", None)[0] for s in REF]
    p3 = pd.concat(p3_parts, axis=1).fillna(0).sum(axis=1)
    base_vol = p3[(p3.index >= SEL[0]) & (p3.index < SEL[1])].std()

    res = dict(schema_version="alt_program_v1", plan_commit="294df844", status="CANDIDATE_FROM_SEEN_HISTORY", a6_choices=log6, rules={})
    sel_scaled = {}
    for cost in ("taker", "mixed"):
        for r in RULES:
            nets, grosses, coin_sel = [], [], {}
            for s in ALTS:
                coef = inv_coef[s] if r == "A5" else pd.Series(1 / 13, index=days)
                n, g, _ = ce.coin_book(frames[s], pd.Series(W[r][s], index=days), coef, cost, None)
                nets.append(n)
                grosses.append(g)
                coin_sel[s] = round(float(n[(n.index >= SEL[0]) & (n.index < SEL[1])].sum() * 100), 1)
            net = pd.concat(nets, axis=1).fillna(0).sum(axis=1)
            gross = pd.concat(grosses, axis=1).fillna(0).sum(axis=1)
            sel = net[(net.index >= SEL[0]) & (net.index < SEL[1])]
            scale = float(base_vol / sel.std()) if sel.std() > 0 else 0.0
            if cost == "taker":
                sel_scaled[r] = net * scale
            d = pd.DataFrame(dict(net=net * scale, gross=gross * scale))
            m = {p: cm.metrics(d, *w) for p, w in (("selection", SEL), ("test", TEST), ("last3m", L3W))}
            reg_out = {}
            for pn, (lo, hi) in (("selection", SEL), ("full", (SEL[0], TEST[1]))):
                y = net[(net.index >= lo) & (net.index < hi)]
                x = p3.reindex(y.index).fillna(0)
                b = float(np.cov(y, x)[0, 1] / np.var(x, ddof=1))
                e = y - b * x
                se = newey_west_se(e.to_numpy(), lags=5)
                reg_out[pn] = dict(corr=round(float(y.corr(x)), 3), alpha_pct_per_year=round(float(e.mean() * 365 * scale * 100), 1),
                                   alpha_t=round(float(e.mean() / se), 2) if se else None)
            share = float(np.mean([v > 0 for v in coin_sel.values()]))
            ok = bool(m["selection"].get("sharpe", -9) >= 1.0 and (reg_out["selection"]["alpha_t"] or 0) >= 1.65 and share >= 0.6)
            res["rules"][f"{r}|{cost}"] = dict(scale=round(scale, 3), risk_matched=m, vs_P3=reg_out, coin_selection_net_pct=coin_sel,
                                               coins_positive_share=round(share, 2), passes=ok)
            print(f"{r}|{cost:5s} scale {scale:4.2f} | SEL cagr {m['selection']['cagr_pct']} sh {m['selection']['sharpe']} dd {m['selection']['max_dd_pct']} | "
                  f"TEST {m['test']['total_pct']}% sh {m['test']['sharpe']} dd {m['test']['max_dd_pct']} -b5 {m['test']['without_best5_pct']} | L3 {m['last3m']['total_pct']} | "
                  f"vsP3 sel corr {reg_out['selection']['corr']} a {reg_out['selection']['alpha_pct_per_year']}% t {reg_out['selection']['alpha_t']} "
                  f"full t {reg_out['full']['alpha_t']} | coins+ {share:.2f} | PASS {ok}", flush=True)
    combo = pd.concat(list(sel_scaled.values()), axis=1).mean(axis=1)
    cs = combo[(combo.index >= SEL[0]) & (combo.index < SEL[1])]
    k = float(base_vol / cs.std())
    d = pd.DataFrame(dict(net=combo * k, gross=0.0))
    m = {p: cm.metrics(d, *w) for p, w in (("selection", SEL), ("test", TEST), ("last3m", L3W))}
    y = combo[(combo.index >= SEL[0]) & (combo.index < SEL[1])]
    x = p3.reindex(y.index).fillna(0)
    b = float(np.cov(y, x)[0, 1] / np.var(x, ddof=1))
    e = y - b * x
    se = newey_west_se(e.to_numpy(), lags=5)
    corr_rules = pd.concat(list(sel_scaled.values()), axis=1, keys=list(sel_scaled))
    corr_rules = corr_rules[(corr_rules.index >= SEL[0]) & (corr_rules.index < SEL[1])].corr().round(2).to_dict()
    res["combo_taker"] = dict(scale=round(k, 3), risk_matched=m, vs_P3_selection=dict(corr=round(float(y.corr(x)), 3), alpha_t=round(float(e.mean() / se), 2)),
                              rule_correlation_selection=corr_rules,
                              passes=bool(m["selection"]["sharpe"] >= 1.0 and float(e.mean() / se) >= 1.65))
    print(f"COMBO   scale {k:4.2f} | SEL cagr {m['selection']['cagr_pct']} sh {m['selection']['sharpe']} dd {m['selection']['max_dd_pct']} | TEST {m['test']['total_pct']}% "
          f"sh {m['test']['sharpe']} dd {m['test']['max_dd_pct']} -b5 {m['test']['without_best5_pct']} | L3 {m['last3m']['total_pct']} | vsP3 {res['combo_taker']['vs_P3_selection']} "
          f"| PASS {res['combo_taker']['passes']}")
    # P3 + COMBO 50/50 (descriptive): does the alt leg improve the whole book?
    p3s = p3 * float(base_vol / p3[(p3.index >= SEL[0]) & (p3.index < SEL[1])].std())
    both = (p3s + combo * k) / 2
    bs = both[(both.index >= SEL[0]) & (both.index < SEL[1])]
    both = both * float(base_vol / bs.std())
    m2 = {p: cm.metrics(pd.DataFrame(dict(net=both, gross=0.0)), *w) for p, w in (("selection", SEL), ("test", TEST), ("last3m", L3W))}
    res["P3_plus_COMBO_5050"] = m2
    print(f"P3+COMBO 50/50 | SEL cagr {m2['selection']['cagr_pct']} sh {m2['selection']['sharpe']} dd {m2['selection']['max_dd_pct']} cal {m2['selection']['calmar']} | "
          f"TEST {m2['test']['total_pct']}% sh {m2['test']['sharpe']} dd {m2['test']['max_dd_pct']} | L3 {m2['last3m']['total_pct']}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "alt_program.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("passing", [k for k, v in res["rules"].items() if v["passes"]], "| combo", res["combo_taker"]["passes"])


if __name__ == "__main__":
    main()
