"""CROWD altcoin basket on the dynamic universe (monthly top-15 by trailing volume, >=180d listed, delisted included) vs the fixed 13 alts.

Plan: analysis/strategy_factory/ideas/alt_dynamic_universe_20261015/PLAN.md (commit 4b82ddd6), written before results.
Rules as alt_program (OWN, BTC, A1, A2, A3, A4, OWN_BR); main basket AVG7 = mean of the seven rule returns per coin; coin weight 1/15 while a member.
Usage: python tools/alt_dynamic.py OUT_DIR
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
import alt_program as ap  # noqa: E402
import crowd_variants as cv  # noqa: E402
import crowd_multicoin as cm  # noqa: E402
import crowd_economics as ce  # noqa: E402
import combo_context_study as cc  # noqa: E402
from crowd_sizing import pct, mult  # noqa: E402
from research.validation.staged_gates import newey_west_se  # noqa: E402

UNIVERSE = ROOT / "data/snapshots/universe_20261015/universe.json"
SNAPS = [ROOT / f"data/snapshots/{x}" for x in ("xcoinsU_20261015", "xcoins14_20261015", "xcoins_20261013", "xcoinsC_20261015")]
BYBIT = (ROOT / "data/snapshots/crowd_xex_bybit14_20261015", ROOT / "data/snapshots/crowd_xex_bybitC_20261015")
MENU = ("OWN", "BTC", "A1", "A2", "A3", "A4", "OWN_BR")
SEL, TEST, L3W = ap.SEL, ap.TEST, ap.L3W
HOUR = pd.Timedelta(hours=1)


def snap_for(sym):
    for sn in SNAPS:
        if all((sn / f"{sym}_{k}.parquet").exists() for k in ("klines_1h", "metrics_5m", "funding")):
            return sn
    return None


def alt_frame(sym, grid):
    sn = snap_for(sym)
    k = pd.read_parquet(sn / f"{sym}_klines_1h.parquet", columns=["timestamp", "close"])
    close = pd.Series(k["close"].astype(float).to_numpy(), index=cc._utc(k["timestamp"]) + HOUR).sort_index()
    close = close[~close.index.duplicated(keep="last")].reindex(grid)
    m = pd.read_parquet(sn / f"{sym}_metrics_5m.parquet", columns=["create_time", "count_long_short_ratio"])
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    glob = cc.known(m.sort_index()["count_long_short_ratio"].astype(float).dropna(), grid)
    fr = sn / f"{sym}_funding.parquet"
    fund = cc.funding_hourly(fr, grid) if len(pd.read_parquet(fr)) else pd.Series(0.0, index=grid)
    f = pd.DataFrame(dict(close=close, fund_hourly=fund, global_ls_z=cc.z(glob)), index=grid)
    f["z24"] = f["global_ls_z"].rolling(24, min_periods=12).mean()
    f["bybit_z24"] = np.nan
    for b in BYBIT:
        if (b / "bybit" / f"{sym}_account_ratio.parquet").exists():
            f["bybit_z24"] = cc.z(cv.xex.ratio_series(b, "bybit", sym.replace("USDT", ""), grid)[0]).rolling(24, min_periods=12).mean()
            break
    return f


def side_of(z, thr):
    s = np.where(z > thr, -1.0, np.where(z < -thr, 1.0, 0.0))
    s[~np.isfinite(z)] = 0.0
    return s


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    uni = json.loads(UNIVERSE.read_text(encoding="utf-8"))
    grid = pd.date_range(cc.START + HOUR, cc.END, freq="h", tz="UTC")
    days = grid[grid.hour == 0]
    members = sorted({x["symbol"] for v in uni["months"].values() for x in v})
    missing = [s for s in members if snap_for(s) is None]
    syms = [s for s in members if s not in missing]
    print("members", len(members), "with data", len(syms), "missing", missing, flush=True)
    b = ap.build()  # REF frames + fixed-13 weights for the comparison basket
    frames = {s: b["frames"][s] for s in ap.REF}
    for s in syms:
        frames[s] = alt_frame(s, grid)
    member = pd.DataFrame(False, index=days, columns=syms)
    for m0, lst in uni["months"].items():
        t0 = pd.Timestamp(m0, tz="UTC")
        rows = (days >= t0) & (days < t0 + pd.offsets.MonthBegin(1))
        for x in lst:
            if x["symbol"] in member.columns:
                member.loc[rows, x["symbol"]] = True
    Z = pd.DataFrame({s: frames[s]["z24"].reindex(days) for s in frames})
    base = cv.variants()["BASE"]
    btc_w = pd.Series(base(frames["BTC"]), index=grid).reindex(days)
    s_btc = side_of(frames["BTC"]["z24"].reindex(days).to_numpy(), .5)
    one15 = pd.Series(1 / 15, index=days)
    active = pd.concat([pd.DataFrame(True, index=days, columns=list(ap.REF)), member], axis=1)  # peers: P3 always + this month's alt universe
    rule_net = {r: [] for r in MENU}
    for s in syms:
        f = frames[s]
        mem = member[s]
        peers = Z.drop(columns=[s]).where(active.drop(columns=[s]))
        lm = pd.Series(mult(pct((peers > .5).where(peers.notna()).mean(axis=1)).fillna(.5)), index=days)
        sm = pd.Series(mult(pct((peers < -.5).where(peers.notna()).mean(axis=1)).fillna(.5)), index=days)
        reg = pd.Series(cv.regime(f), index=grid).reindex(days).to_numpy()

        def size(side):
            return side * np.where(side == 0, 0.0, np.where(side * np.nan_to_num(reg) > 0, 1.0, 0.5))

        def breadth(w):
            return w * np.where(w < 0, lm, np.where(w > 0, sm, 1.0))
        z_own = Z[s].to_numpy()
        own = pd.Series(base(f), index=grid).reindex(days).to_numpy()
        s2 = side_of(z_own, 1.0)
        agree = (-s2) * peers.mean(axis=1).to_numpy() > 0.5
        zb = f["bybit_z24"].reindex(days).to_numpy()
        both = ((z_own > .5) & (zb > .5)) | ((z_own < -.5) & (zb < -.5))
        W = dict(OWN=own, BTC=btc_w.to_numpy(), A1=breadth(btc_w.to_numpy()), A2=size(np.where(agree, s2, 0.0)),
                 A3=size(np.where((s2 != 0) & (s2 == s_btc), s2, 0.0)), A4=size(np.where(both, side_of(z_own, .5), 0.0)), OWN_BR=breadth(own))
        for r in MENU:
            w = pd.Series(np.nan_to_num(W[r]), index=days).where(mem, 0.0)
            rule_net[r].append(ce.coin_book(f, w, one15, "taker", None)[0])
    dyn = {r: pd.concat(v, axis=1).fillna(0).sum(axis=1) for r, v in rule_net.items()}
    dyn["AVG7"] = pd.concat([dyn[r] for r in MENU], axis=1).mean(axis=1)
    # fixed 13 comparison (alt_program weights, 1/13)
    fixed = {}
    coef13 = pd.Series(1 / 13, index=days)
    for r in MENU:
        fixed[r] = pd.concat([ce.coin_book(b["frames"][s], pd.Series(b["W"][r][s], index=days), coef13, "taker", None)[0] for s in ap.ALTS], axis=1).fillna(0).sum(axis=1)
    fixed["AVG7"] = pd.concat([fixed[r] for r in MENU], axis=1).mean(axis=1)
    p3 = pd.concat([ce.coin_book(frames[s], pd.Series(base(frames[s]), index=grid).reindex(days), pd.Series(1 / 3, index=days), "taker", None)[0]
                    for s in ap.REF], axis=1).fillna(0).sum(axis=1)
    base_vol = p3[(p3.index >= SEL[0]) & (p3.index < SEL[1])].std()
    res = dict(schema_version="alt_dynamic_v1", plan_commit="4b82ddd6", status="SEEN_HISTORY", members=len(members), missing=missing, books={})

    def report(name, net):
        sel = net[(net.index >= SEL[0]) & (net.index < SEL[1])]
        scale = float(base_vol / sel.std())
        d = pd.DataFrame(dict(net=net * scale, gross=0.0))
        m = {p: cm.metrics(d, *w) for p, w in (("selection", SEL), ("test", TEST), ("last3m", L3W))}
        x = p3.reindex(sel.index).fillna(0)
        bb = float(np.cov(sel, x)[0, 1] / np.var(x, ddof=1))
        e = sel - bb * x
        se = newey_west_se(e.to_numpy(), lags=5)
        res["books"][name] = dict(scale=round(scale, 3), risk_matched=m, vs_P3_selection=dict(corr=round(float(sel.corr(x)), 3), alpha_t=round(float(e.mean() / se), 2)))
        print(f"{name:14s} | SEL cagr {m['selection']['cagr_pct']} sh {m['selection']['sharpe']} dd {m['selection']['max_dd_pct']} | TEST {m['test']['total_pct']}% "
              f"sh {m['test']['sharpe']} dd {m['test']['max_dd_pct']} -b5 {m['test']['without_best5_pct']} | L3 {m['last3m']['total_pct']} | "
              f"vsP3 {res['books'][name]['vs_P3_selection']}", flush=True)
    for r in ("AVG7", "A1", "A3", "OWN", "BTC"):
        report(f"DYN_{r}", dyn[r])
        report(f"FIX13_{r}", fixed[r])
    report("P3", p3)
    d, f13 = res["books"]["DYN_AVG7"]["risk_matched"], res["books"]["FIX13_AVG7"]["risk_matched"]
    res["dynamic_better"] = bool(d["selection"]["sharpe"] > f13["selection"]["sharpe"] and d["test"]["sharpe"] >= f13["test"]["sharpe"] - 0.1)
    print("dynamic better than fixed 13:", res["dynamic_better"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "alt_dynamic.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
