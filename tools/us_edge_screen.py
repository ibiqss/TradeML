"""US-market independent edge screen: 11 pre-registered ETF families, selection 2000-2015, untouched test 2016-2026.

Plan: analysis/reports/us_edge_20261017/PLAN_us_screen.md (written before results).
Usage: python tools/us_edge_screen.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from crowd_alt_beta import ols_nw  # noqa: E402

SNAP = ROOT / "data/snapshots/us_markets_20261017"
SEL0, SEL1, TEST1 = pd.Timestamp("2000-01-03"), pd.Timestamp("2016-01-01"), pd.Timestamp("2026-10-17")
COST = dict(SPY=2, QQQ=2, IWM=2, XLK=2, XLF=2, XLE=2, XLV=2, XLY=2, XLP=2, XLI=2, XLU=2, XLB=2, TLT=3, IEF=3, GLD=3, EFA=3, EEM=3, HYG=3, SVXY=10)
SECTORS = ("XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB")


def yahoo(sym):
    f = pd.read_parquet(SNAP / f"yahoo/{sym}.parquet")
    f.index = pd.to_datetime(f["date"])
    f = f[~f.index.duplicated(keep="last")].sort_index()
    k = (f["adjclose"] / f["close"]) if "adjclose" in f else 1.0
    return pd.DataFrame(dict(open=f["open"] * k, close=f["adjclose"] if "adjclose" in f else f["close"]))


def cboe_close(name):
    f = pd.read_parquet(SNAP / f"cboe/{name}_History.parquet")
    return pd.Series(f["close"].astype(float).to_numpy(), index=pd.to_datetime(f["date"])).sort_index()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    spy = yahoo("SPY")
    cal = spy.index[(spy.index >= pd.Timestamp("1999-01-01"))]
    irx = yahoo("IDX_IRX")["close"].reindex(cal).ffill() / 100 / 252
    P = {s: yahoo(s).reindex(cal) for s in set(COST) | {"QQQ", "IWM"}}

    def R(s):  # open(t+1) -> open(t+2), labelled t: the return of a position decided at the close of t
        o = P[s]["open"]
        return o.shift(-2) / o.shift(-1) - 1

    RET = {s: R(s) for s in P}
    rf = irx.shift(-1).fillna(0.0)
    bench = (RET["SPY"] - rf)

    def book(W, short_borrow=False):
        """W: DataFrame of weights decided at each close (columns = symbols). Excess return labelled by decision day."""
        x = pd.Series(0.0, index=cal)
        for s in W.columns:
            w = W[s].reindex(cal).fillna(0.0)
            x += w * (RET[s] - rf) - (w - w.shift(1).fillna(0.0)).abs() * COST[s] / 1e4
            if short_borrow:
                x -= w.clip(upper=0).abs() * 0.01 / 252
        return x.where(RET["SPY"].notna())

    bench_cc = (P["SPY"]["close"].shift(-1) / P["SPY"]["close"] - 1 - irx.shift(-1).fillna(0.0))  # close(t) -> close(t+1)

    def stats(x, a, b, bmk=None):
        x = x[(x.index >= a) & (x.index < b)].dropna()
        y = (bench if bmk is None else bmk).reindex(x.index)
        d = pd.concat([x, y], axis=1).dropna()
        if len(d) < 250 or d.iloc[:, 0].std() == 0:
            return dict(days=len(d))
        coef, t, _ = ols_nw(d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy(), lags=10)
        eq = (1 + d.iloc[:, 0]).cumprod()
        return dict(days=len(d), sharpe=round(float(d.iloc[:, 0].mean() / d.iloc[:, 0].std() * math.sqrt(252)), 2), ann_excess_pct=round(float(d.iloc[:, 0].mean() * 252 * 100), 2),
                    max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1), beta=round(float(coef[1]), 2), alpha_ann_pct=round(float(coef[0] * 252 * 100), 2),
                    alpha_t=round(float(t[0]), 2), spy_sharpe=round(float(d.iloc[:, 1].mean() / d.iloc[:, 1].std() * math.sqrt(252)), 2))

    close = {s: P[s]["close"] for s in P}
    W = {}
    # 1 TREND_SPY
    for N in (100, 150, 200):
        W[("TREND_SPY", f"N{N}")] = pd.DataFrame(dict(SPY=(close["SPY"] > close["SPY"].rolling(N).mean()).astype(float)))
    # 2 TSMOM (vol targeted, long/short)
    assets = ("SPY", "QQQ", "TLT", "GLD", "EFA", "EEM")
    for name, looks in (("L12", (252,)), ("AVG", (21, 63, 126, 252))):
        cols = {}
        for s in assets:
            c = close[s]
            sig = sum(np.sign(c / c.shift(L) - 1) for L in looks) / len(looks)
            vol = c.pct_change().rolling(63, min_periods=40).std() * math.sqrt(252)
            cols[s] = (sig * (0.10 / vol).clip(upper=3) / len(assets)).where(c.notna())
        W[("TSMOM", name)] = pd.DataFrame(cols)
    # 3 SECTOR_MOM (monthly top 3)
    month_end = pd.Series(cal, index=cal).groupby(cal.to_period("M")).transform("max") == pd.Series(cal, index=cal)
    for L in (3, 6, 12):
        ret_L = pd.DataFrame({s: close[s] / close[s].shift(21 * L) - 1 for s in SECTORS})
        w = pd.DataFrame(np.nan, index=cal, columns=SECTORS)
        for t in cal[month_end.to_numpy()]:
            r = ret_L.loc[t].dropna()
            if len(r) >= 9:
                top = r.nlargest(3).index
                w.loc[t] = [1 / 3 if s in top else 0.0 for s in SECTORS]
        W[("SECTOR_MOM", f"L{L}")] = w.ffill()
    # 4 VIX_CARRY
    ratio = (cboe_close("VIX") / cboe_close("VIX3M")).reindex(cal).ffill(limit=3)
    for x in (0.90, 0.95, 1.00):
        W[("VIX_CARRY", f"x{x:.2f}")] = pd.DataFrame(dict(SVXY=(ratio < x).astype(float).where(close["SVXY"].notna())))
    # 6 TOM
    pos_in_month = pd.Series(1, index=cal).groupby(cal.to_period("M")).cumcount()
    from_end = pd.Series(1, index=cal)[::-1].groupby(cal[::-1].to_period("M")).cumcount()[::-1]
    for K in (1, 2, 4):
        inwin = ((from_end < K) | (pos_in_month < 3)).astype(float)
        W[("TOM", f"K{K}")] = pd.DataFrame(dict(SPY=inwin.shift(-1).fillna(0.0)))  # decided at t for day t+1
    # 7 MR_RSI2
    c = close["SPY"]
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    sma200 = c.rolling(200).mean()
    for r in (5, 10, 20):
        pos, p = [], 0.0
        for rv, cv, sv in zip(rsi.to_numpy(), c.to_numpy(), sma200.to_numpy()):
            if p == 0 and np.isfinite(sv) and cv > sv and rv < r:
                p = 1.0
            elif p == 1 and rv > 70:
                p = 0.0
            pos.append(p)
        W[("MR_RSI2", f"r{r}")] = pd.DataFrame(dict(SPY=pd.Series(pos, index=cal)))
    # 8 VOL_MANAGED
    vol21 = c.pct_change().rolling(21, min_periods=15).std() * math.sqrt(252)
    for tv in (0.10, 0.15, 0.20):
        W[("VOL_MANAGED", f"t{int(tv * 100)}")] = pd.DataFrame(dict(SPY=(tv / vol21).clip(upper=2.0)))
    # 9 CREDIT
    hl = close["HYG"] / yahoo("LQD")["close"].reindex(cal)
    for N in (50, 100, 200):
        W[("CREDIT", f"N{N}")] = pd.DataFrame(dict(SPY=(hl > hl.rolling(N).mean()).astype(float).where(hl.rolling(N).mean().notna())))
    # 10 PUTCALL
    a = pd.read_parquet(SNAP / "cboe/pc_archive_equitypc.parquet")
    b = pd.read_parquet(SNAP / "cboe/pc_daily_2019_on.parquet")
    pc = pd.concat([pd.Series(pd.to_numeric(a["p/c_ratio"], errors="coerce").to_numpy(), index=pd.to_datetime(a["date"])),
                    pd.Series(b["equity_putcall_ratio"].astype(float).to_numpy(), index=pd.to_datetime(b["date"]))]).sort_index()
    pc = pc[~pc.index.duplicated(keep="last")].reindex(cal)
    m10 = pc.rolling(10, min_periods=8).mean()
    zpc = (m10 - m10.rolling(252, min_periods=200).mean()) / m10.rolling(252, min_periods=200).std()
    for z0, H in ((1.0, 5), (1.0, 10), (1.5, 10)):
        trig = (zpc > z0).astype(float)
        W[("PUTCALL", f"z{z0}_H{H}")] = pd.DataFrame(dict(SPY=trig.rolling(H, min_periods=1).max().where(zpc.notna())))
    # 11 BOND_EQ
    for L in (1, 3, 6):
        rs, rt = close["SPY"] / close["SPY"].shift(21 * L) - 1, close["TLT"] / close["TLT"].shift(21 * L) - 1
        w = pd.DataFrame(np.nan, index=cal, columns=["SPY", "TLT"])
        for t in cal[month_end.to_numpy()]:
            if np.isfinite(rs.get(t, np.nan)) and np.isfinite(rt.get(t, np.nan)):
                w.loc[t] = [1.0, 0.0] if rs[t] >= rt[t] else [0.0, 1.0]
        W[("BOND_EQ", f"L{L}")] = w.ffill()
    # books
    X = {k: book(v, short_borrow=(k[0] == "TSMOM")) for k, v in W.items()}
    for s in ("SPY", "QQQ", "IWM"):  # 5 OVERNIGHT: close(t) -> open(t+1), every day
        o, cl = P[s]["open"], P[s]["close"]
        X[("OVERNIGHT", s)] = (o.shift(-1) / cl - 1 - 2 * 1 / 1e4 - irx.shift(-1).fillna(0.0)).where(o.shift(-1).notna())
    res = dict(schema_version="us_edge_screen_v1", status="PRE_REGISTERED_SCREEN", families={})
    fams = sorted({k[0] for k in X})
    for fam in fams:
        cells = {k[1]: X[k] for k in X if k[0] == fam}
        # overnight returns live inside the close(t)->close(t+1) window: benchmark must be aligned to it (bug fix 2026-10-17, see RESULTS)
        bmk = bench_cc if fam == "OVERNIGHT" else None
        sel = {c: stats(x, SEL0, SEL1, bmk) for c, x in cells.items()}
        pick = max(sel, key=lambda c: sel[c].get("alpha_t", -99))
        pos_share = float(np.mean([v.get("alpha_ann_pct", -1) > 0 for v in sel.values()]))
        passed_sel = bool(sel[pick].get("alpha_t", -99) >= 2.0 and pos_share >= 2 / 3)
        test = stats(cells[pick], SEL1, TEST1, bmk)
        res["families"][fam] = dict(selection=sel, pick=pick, grid_positive_share=round(pos_share, 2), passed_selection=passed_sel, test_pick=test,
                                    test_all_cells_shown_after=({c: stats(x, SEL1, TEST1, bmk) for c, x in cells.items()}))
        print(f"{fam:12s} pick {pick:8s} sel: alpha {sel[pick].get('alpha_ann_pct')}% t {sel[pick].get('alpha_t')} sh {sel[pick].get('sharpe')} beta {sel[pick].get('beta')} "
              f"(grid+ {pos_share:.2f}) pass {passed_sel} | TEST: alpha {test.get('alpha_ann_pct')}% t {test.get('alpha_t')} sh {test.get('sharpe')} dd {test.get('max_dd_pct')} "
              f"(SPY sh {test.get('spy_sharpe')})", flush=True)
    cand = [f for f in fams if res["families"][f]["passed_selection"]]
    pv = {f: float(1 - norm.cdf(res["families"][f]["test_pick"].get("alpha_t", -9))) for f in cand}
    run = 0.0
    for i, f in enumerate(sorted(pv, key=pv.get)):
        run = max(run, min(1.0, (len(pv) - i) * pv[f]))
        t = res["families"][f]["test_pick"]
        res["families"][f]["test_holm_p"] = round(run, 3)
        res["families"][f]["accepted"] = bool(t.get("alpha_ann_pct", -1) > 0 and t.get("alpha_t", -9) >= 1.0 and run <= 0.10)
    res["accepted"] = [f for f in fams if res["families"][f].get("accepted")]
    print("passed selection", cand, "| accepted", res["accepted"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "us_edge_screen.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
