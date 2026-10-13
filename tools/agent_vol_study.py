"""Volatility / options-implied study (agent_vol_20261013). Exploration only, not evidence.

Rules fixed in analysis/strategy_factory/ideas/agent_vol_20261013/PLAN.md before outcomes were computed.
Imports the causal hourly feature frames from tools/combo_context_study.build() (indexed by known time).

Usage: python tools/agent_vol_study.py OUT_JSON
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from combo_context_study import build  # noqa: E402

SYMS = ("BTC", "ETH", "SOL")
SEL = ("2022-03-01", "2025-11-01")
TEST = ("2025-11-01", "2026-10-12")
LAST3 = ("2026-07-11", "2026-10-12")
TV, WCAP, COST = 0.30, 2.0, 0.001
ANN = math.sqrt(8760)


def prepare():
    frames, _ = build()
    hourly, daily = {}, {}
    for s in SYMS:
        f = frames[s].copy()
        lr = np.log(f["close"]).diff()
        f["rv30"] = lr.rolling(720, min_periods=360).std() * ANN
        f["rv90"] = lr.rolling(2160, min_periods=1080).std() * ANN
        f["dv"] = f["dvol_minus_rv30"] + f["rv30"]  # DVOL/100 (BTC's for SOL)
        f["dvpct_max72"] = f["dvol_pct90"].rolling(72, min_periods=1).max()
        f["hi20_prev"] = f["high"].rolling(480, min_periods=240).max().shift(1)
        f["lo20_prev"] = f["low"].rolling(480, min_periods=240).min().shift(1)
        f["fwd_ret"] = f["close"].shift(-24) / f["close"] - 1
        f["fwd_fund"] = f["fund_hourly"][::-1].rolling(24, min_periods=1).sum()[::-1].shift(-1)
        f["fwd14_ret"] = f["close"].shift(-336) / f["close"] - 1
        f["fwd14_rv"] = lr[::-1].rolling(336, min_periods=300).std()[::-1].shift(-1) * ANN
        hourly[s] = f
    btc = hourly["BTC"]
    for s in SYMS:
        f = hourly[s]
        f["iv"] = f["dv"] if s != "SOL" else btc["dv"] * f["rv90"] / btc["rv90"]
        f["vrp"] = f["iv"] - f["rv30"]
    x = np.log(hourly["ETH"]["dv"] / btc["dv"])
    spread_z = {W: (x - x.rolling(W * 24, min_periods=W * 12).mean()) / x.rolling(W * 24, min_periods=W * 12).std() for W in (30, 90)}
    for s in SYMS:
        d = hourly[s][hourly[s].index.hour == 0].copy()
        for W in (30, 90):
            d[f"spread_z{W}"] = spread_z[W].reindex(d.index)
        daily[s] = d
    return hourly, daily


def sgn(x):
    return np.sign(x).fillna(0.0)


def signals(daily, fam, p):
    """Return {sym: signal series in [-1,1]} and vol-forecast column name."""
    out = {}
    for s in SYMS:
        d = daily[s]
        if fam == "A":
            sig = d["tsmom"].fillna(0.0)
            if p.get("gate") == "vrp":
                sig = sig.where(d["vrp"] > p["g"], 0.0)
            elif p.get("gate") == "pct":
                sig = sig.where(d["dvol_pct90"] <= p["q"], 0.0)
            if p["sides"] == "long_only":
                sig = sig.clip(lower=0)
        elif fam == "B":
            if p["trig"] == "spike":
                ev = (d["dvol_chg24"] >= p["k"]) & (d["ret_72h"] <= 0)
            else:
                ev = (d["dvpct_max72"] >= 0.9) & (d["dvol_chg24"] <= -p["d"])
            sig = ev.astype(float).rolling(p["H"], min_periods=1).max()
        elif fam == "C":
            high = (d["vrp"] < 0) if p["state"] == "vrp" else (d["dvol_pct90"] >= p["q"])
            ret = d["ret_72h"] if p["L"] == "72h" else d["ret_7d"]
            sig = pd.Series(np.where(high, -sgn(ret), d["tsmom"].fillna(0.0)), index=d.index)
        elif fam == "D":
            st = ((d["dvol_pct90"] <= p["p"]) & (d["rv7_rv90_pct365"] <= 0.3)).astype(float).rolling(5, min_periods=1).max() > 0
            trig = pd.Series(np.where(st & (d["close"] > d["hi20_prev"]), 1.0, np.where(st & (d["close"] < d["lo20_prev"]), -1.0, np.nan)), index=d.index)
            sig = trig.ffill(limit=p["H"] - 1).fillna(0.0)
        elif fam == "E":
            if s == "SOL":
                sig = pd.Series(0.0, index=d.index)
            else:
                se = (-p["dir"] * (d[f"spread_z{p['W']}"] / 2).clip(-1, 1)).fillna(0.0)
                sig = se if s == "ETH" else -se
        out[s] = sig.fillna(0.0)
    return out, ("rv30" if p.get("vol") == "RV" else "iv")


def book(daily, sig, volcol):
    """Daily portfolio net returns + per-coin weights/pnl."""
    ws, pnls = {}, {}
    for s in SYMS:
        d = daily[s]
        w = (sig[s] * TV / d[volcol]).clip(-WCAP, WCAP).fillna(0.0)
        gross = w * (d["fwd_ret"] - d["fwd_fund"])
        cost = COST * w.diff().abs().fillna(w.abs())
        pnl = (gross - cost).where(d["fwd_ret"].notna(), np.nan)
        ws[s], pnls[s] = w, pnl
    W, P = pd.DataFrame(ws), pd.DataFrame(pnls)
    return P.mean(axis=1).dropna(), W, P


def runs(w, pnl):
    out = []
    side, acc = 0.0, 0.0
    for wi, pi in zip(w.to_numpy(), pnl.fillna(0).to_numpy()):
        si = np.sign(wi)
        if si != side:
            if side != 0:
                out.append(acc)
            side, acc = si, 0.0
        if si != 0:
            acc += pi
    if side != 0:
        out.append(acc)
    return out


def stats(r, W, P, lo, hi):
    m = (r.index >= pd.Timestamp(lo, tz="UTC")) & (r.index < pd.Timestamp(hi, tz="UTC"))
    x = r[m]
    if len(x) < 5:
        return None
    eq = (1 + x).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    tr = []
    for s in SYMS:
        idx = x.index
        tr += runs(W[s].reindex(idx).fillna(0), P[s].reindex(idx) / 3)
    sh = float(x.mean() / x.std() * math.sqrt(365)) if x.std() > 0 else 0.0
    return dict(total_pct=round(float(eq.iloc[-1] - 1) * 100, 1), sharpe=round(sh, 2), max_dd_pct=round(dd * 100, 1),
                trades=len(tr), win_rate=round(float(np.mean([t > 0 for t in tr])), 2) if tr else None,
                avg_gross=round(float(W.reindex(x.index).abs().mean(axis=1).mean()), 2),
                active_days_pct=round(float((W.reindex(x.index).abs().sum(axis=1) > 0).mean()) * 100, 0))


def grid():
    g = [("A", dict(vol="RV", sides="both", ref=True))]
    g += [("A", dict(sides=sd)) for sd in ("both", "long_only")]
    g += [("A", dict(gate="vrp", g=gv, sides=sd)) for gv, sd in product((-0.10, 0.0, 0.10), ("both", "long_only"))]
    g += [("A", dict(gate="pct", q=q, sides=sd)) for q, sd in product((0.5, 0.7, 0.9), ("both", "long_only"))]
    g += [("B", dict(trig="spike", k=k, H=H)) for k, H in product((0.10, 0.15, 0.20), (3, 7, 14))]
    g += [("B", dict(trig="crush", d=dd, H=H)) for dd, H in product((0.05, 0.10), (3, 7, 14))]
    g += [("C", dict(state="pct", q=q, L=L)) for q, L in product((0.7, 0.8), ("72h", "7d"))]
    g += [("C", dict(state="vrp", L=L)) for L in ("72h", "7d")]
    g += [("D", dict(p=pp, H=H)) for pp, H in product((0.2, 0.35), (5, 10))]
    g += [("E", dict(W=W, dir=dr)) for W, dr in product((30, 90), (1, -1))]
    return g


def current_read(hourly, daily):
    read = {}
    for s in SYMS:
        f = hourly[s].iloc[-1]
        read[s] = dict(time=str(hourly[s].index[-1]), iv=round(float(f["iv"]), 3), iv_source="DVOL" if s != "SOL" else "BTC DVOL x rv90 ratio (proxy)",
                       rv30=round(float(f["rv30"]), 3), vrp=round(float(f["vrp"]), 3), dvol_pct90=round(float(f["dvol_pct90"]), 2),
                       dvol_chg24=round(float(f["dvol_chg24"]), 3), dvol_chg7d=round(float(np.log(hourly[s]["dv"].iloc[-1] / hourly[s]["dv"].iloc[-169])), 3),
                       rv7_rv90=round(float(f["rv7_rv90"]), 2), rv7_rv90_pct365=round(float(f["rv7_rv90_pct365"]), 2), tsmom=float(f["tsmom"]),
                       spread_z90_eth_btc=round(float(daily[s]["spread_z90"].iloc[-1]), 2))
    # conditional table (selection period, pooled, daily)
    rows = []
    for s in SYMS:
        d = daily[s]
        d = d[(d.index >= pd.Timestamp(SEL[0], tz="UTC")) & (d.index < pd.Timestamp(SEL[1], tz="UTC"))]
        rows.append(pd.DataFrame(dict(pct=d["dvol_pct90"], vrp=d["vrp"], ratio=d["fwd14_rv"] / d["rv30"], absr=d["fwd14_ret"].abs(), r=d["fwd14_ret"], sym=s)))
    T = pd.concat(rows).dropna()
    T["pct_b"] = pd.cut(T["pct"], [0, 1 / 3, 2 / 3, 1.0001], labels=["low", "mid", "high"], include_lowest=True)
    T["vrp_b"] = np.where(T["vrp"] > 0, "vrp>0", "vrp<=0")
    tab = T.groupby(["pct_b", "vrp_b"]).agg(n=("r", "size"), fwd14_rv_over_rv30=("ratio", "mean"), mean_abs_ret14=("absr", "mean"),
                                           mean_ret14=("r", "mean"), share_up=("r", lambda v: float((v > 0).mean()))).round(3)
    tab_rows = [dict(pct_bucket=str(a), vrp_bucket=b, **{k: float(v) for k, v in r.items()}) for (a, b), r in tab.iterrows()]
    return read, tab_rows


def main(out):
    hourly, daily = prepare()
    results = []
    for fam, p in grid():
        sig, vc = signals(daily, fam, p)
        r, W, P = book(daily, sig, vc)
        res = dict(family=fam, params=p, sel=stats(r, W, P, *SEL), test=stats(r, W, P, *TEST), last3=stats(r, W, P, *LAST3),
                   now_weights={s: round(float(W[s].iloc[-1]), 2) for s in SYMS})
        yr = {}
        for y in range(2022, 2027):
            st = stats(r, W, P, f"{y}-01-01" if y > 2022 else SEL[0], f"{y + 1}-01-01")
            yr[y] = st["total_pct"] if st else None
        res["years"] = yr
        results.append(res)
    winners = {}
    for fam in "ABCDE":
        cands = [x for x in results if x["family"] == fam and not x["params"].get("ref") and x["sel"] and x["sel"]["trades"] >= 20]
        if cands:
            best = max(cands, key=lambda x: x["sel"]["sharpe"])
            tests = [x["test"]["total_pct"] for x in results if x["family"] == fam and not x["params"].get("ref")]
            winners[fam] = dict(best=best, family_test_median=float(np.median(tests)), family_test_share_pos=float(np.mean([t > 0 for t in tests])),
                                n_configs=len(tests))
    overall = max(winners, key=lambda f: winners[f]["best"]["sel"]["sharpe"])
    # buy and hold equal weight (no rebalancing, no costs)
    bh = {}
    for name, (lo, hi) in dict(sel=SEL, test=TEST, last3=LAST3).items():
        rets = []
        for s in SYMS:
            c = daily[s]["close"]
            c = c[(c.index >= pd.Timestamp(lo, tz="UTC")) & (c.index < pd.Timestamp(hi, tz="UTC"))]
            rets.append(c.iloc[-1] / c.iloc[0] - 1)
        bh[name] = round(float(np.mean(rets)) * 100, 1)
    read, tab = current_read(hourly, daily)
    doc = dict(schema="agent_vol_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", plan="analysis/strategy_factory/ideas/agent_vol_20261013/PLAN.md",
               windows=dict(sel=SEL, test=TEST, last3=LAST3), book=dict(target_vol_per_sleeve=TV, weight_cap=WCAP, cost_per_side=COST),
               buy_hold_eqw_pct=bh, overall_pick=overall, winners=winners, all_results=results, current_read=read, conditional_table=tab)
    Path(out).write_text(json.dumps(doc, indent=1, default=str))
    print("BH", bh, "overall", overall)
    for fam, w in winners.items():
        b = w["best"]
        print(fam, b["params"], "SEL", b["sel"], "\n   TEST", b["test"], "\n   L3", b["last3"], "\n   fam test median", w["family_test_median"], "share+", w["family_test_share_pos"], "now", b["now_weights"])
    print("\nALL:")
    for x in results:
        print(x["family"], x["params"], "sel", x["sel"]["sharpe"], x["sel"]["total_pct"], x["sel"]["trades"], "| test", x["test"]["total_pct"], x["test"]["sharpe"], x["test"]["max_dd_pct"], "| L3", x["last3"]["total_pct"])
    print(json.dumps(read, indent=1))
    for t in tab:
        print(t)


if __name__ == "__main__":
    main(sys.argv[1])
