"""Spot whale flow (>=10k / >=50k USD spot aggTrades) and a daily spot-perp divergence (C3D), standalone and as a CROWD layer.

Plan: analysis/reports/crowd_risk_20261015/PLAN_spot_whales_c3.md (written before results).
Reads the 1h aggTrades partitions directly (spot and futures) from data/snapshots/refresh_20261016.
Usage: python tools/spot_whales_c3.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import options_edge as oe  # noqa: E402
from crowd_sizing import pct  # noqa: E402

SNAP = ROOT / "data/snapshots/refresh_20261016"
COLS = ["timestamp", "agg_trade_quote_volume", "agg_taker_buy_quote_volume", "agg_taker_sell_quote_volume", "agg_large_buy_quote_10k",
        "agg_large_sell_quote_10k", "agg_large_buy_quote_50k", "agg_large_sell_quote_50k"]


def hourly(role, s):
    files = sorted((SNAP / role / "daily_aggtrades_1h" / f"{s}USDT").glob("*.parquet"))
    f = pd.concat([pd.read_parquet(p, columns=COLS) for p in files], ignore_index=True)
    f.index = pd.to_datetime(f["timestamp"], utc=True) + pd.Timedelta(hours=1)  # bar opened at T is known at T+1h
    f = f[~f.index.duplicated(keep="last")].sort_index()
    return f, len(files)


def daily_feats(f, days, N):
    g = f.reindex(pd.date_range(days[0] - pd.Timedelta(days=4), days[-1], freq="h", tz="UTC"))
    vol = g["agg_trade_quote_volume"].rolling(N, min_periods=int(N * 0.9)).sum()
    out = dict(
        flow=(g["agg_taker_buy_quote_volume"] - g["agg_taker_sell_quote_volume"]).rolling(N, min_periods=int(N * 0.9)).sum() / vol,
        w10=(g["agg_large_buy_quote_10k"] - g["agg_large_sell_quote_10k"]).rolling(N, min_periods=int(N * 0.9)).sum() / vol,
        w50=(g["agg_large_buy_quote_50k"] - g["agg_large_sell_quote_50k"]).rolling(N, min_periods=int(N * 0.9)).sum() / vol)
    return {k: oe.z90(v.reindex(days)) for k, v in out.items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    M = lab.p3(1, 0, 0, 0)
    msel = M[M.index < s20.SEL1]
    feats, cover = {}, {}
    for s in ca.REF:
        sp, nsp = hourly("microstructure_spot", s)
        fu, nfu = hourly("microstructure", s)
        cover[s] = dict(spot_days=nsp, futures_days=nfu)
        for N in (24, 72):
            feats[(s, "spot", N)] = daily_feats(sp, days, N)
            feats[(s, "perp", N)] = daily_feats(fu, days, N)
    print("coverage", cover, flush=True)

    def book(sig, H):
        parts = []
        for s in ca.REF:
            w = sig[s].rolling(H, min_periods=1).mean() if H > 1 else sig[s]
            parts.append(s20.win(s20.alt_book(lab.fr[s], w.reindex(grid).to_numpy(), cv.COST), sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).mean(axis=1)

    def wh(z):
        return np.sign(z).where(z.abs() > 1, 0.0).fillna(0.0)

    def c3(zs, zp):
        d = np.sign(zs)
        return d.where((zs * d >= 1) & (zp * d <= -1), 0.0).fillna(0.0)

    tests = {}
    for th in ("w10", "w50"):
        for N in (24, 72):
            tests[f"WH_{th}_N{N}"] = (lambda s, th=th, N=N: (feats[(s, "spot", N)][th],), lambda z: wh(z[0]))
    for src in ("flow", "w10"):
        for N in (24, 72):
            tests[f"C3D_{src}_N{N}"] = (lambda s, src=src, N=N: (feats[(s, "spot", N)][src], feats[(s, "perp", N)]["flow"]), lambda z: c3(z[0], z[1]))
    # confirmed whale rules K1-K4 (plan addendum, fixed before the data finished downloading)
    ctx = {}
    for s in ca.REF:
        fr = lab.fr[s]
        ctx[s] = dict(pz=oe.z90(np.log(fr["close"]).diff(24).reindex(days)), crowd=fr["global_ls_z"].rolling(24, min_periods=12).mean().reindex(days),
                      reg=pd.Series(cv.regime(fr), index=grid).reindex(days))

    def k1(z):
        w, pz = z
        return np.sign(w).where((w.abs() > 1) & (pz.abs() < 0.5), 0.0).fillna(0.0)

    def k2(z):
        w, cr = z
        return pd.Series(np.where((w > 1) & (cr < -0.5), 1.0, np.where((w < -1) & (cr > 0.5), -1.0, 0.0)), index=w.index)

    def k3(z):
        w, rg = z
        return np.sign(w).where((w.abs() > 1) & (np.sign(w) == rg), 0.0).fillna(0.0)

    def k4(z):
        w, pc, pz = z
        return c3(w, pc).where(pz.abs() < 0.5, 0.0).fillna(0.0)

    tests["K1_ABSORB"] = (lambda s: (feats[(s, "spot", 24)]["w10"], ctx[s]["pz"]), k1)
    tests["K2_SMART_VS_RETAIL"] = (lambda s: (feats[(s, "spot", 24)]["w10"], ctx[s]["crowd"]), k2)
    tests["K3_TREND"] = (lambda s: (feats[(s, "spot", 24)]["w10"], ctx[s]["reg"]), k3)
    tests["K4_C3D_ABSORB"] = (lambda s: (feats[(s, "spot", 24)]["w10"], feats[(s, "perp", 24)]["flow"], ctx[s]["pz"]), k4)
    rng = np.random.default_rng(20261016)
    res = dict(schema_version="spot_whales_c3_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", coverage=cover, M=s20.periods(M), rows={}, layer={})
    pvals, series = {}, {"M": M}
    series_only = "--series-only" in sys.argv  # export the daily books only (2026-10-23 rejection ledger); chance tests already in the JSON
    for name, (getz, rule) in tests.items():
        Z = {s: getz(s) for s in ca.REF}
        for H in (1, 3):
            x = book({s: rule(Z[s]) for s in ca.REF}, H)
            series[f"{name}|H{H}"] = x
            if series_only:
                continue
            sel = x[x.index < s20.SEL1]
            null = []
            for _ in range(500):
                k = int(rng.integers(90, len(days) - 90))
                # shift only the spot-flow feature; confirmations stay aligned with prices (tests the spot flow's added information)
                zs = {s: (pd.Series(np.roll(Z[s][0].to_numpy(), k), index=days),) + tuple(Z[s][1:]) for s in ca.REF}
                xn = book({s: rule(zs[s]) for s in ca.REF}, H)
                null.append(oe.sh(xn[xn.index < s20.SEL1]))
            p = float(np.mean(np.array(null) >= oe.sh(sel)))
            comb = 0.7 * msel / msel.std() + 0.3 * sel / sel.std() if sel.std() > 0 else msel
            key = f"{name}|H{H}"
            row = dict(**s20.periods(x), half1=round(oe.sh(sel[sel.index < oe.HALF]), 2), half2=round(oe.sh(sel[sel.index >= oe.HALF]), 2), shift_p=round(p, 3),
                       corr_crowd_sel=round(float(pd.concat([sel, msel], axis=1).corr().iloc[0, 1]), 2), blend_sel_sharpe=round(oe.sh(comb), 2),
                       M_sel_sharpe=round(oe.sh(msel), 2), active_share=round(float(np.mean([(rule(Z[s]) != 0).mean() for s in ca.REF])), 2),
                       yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
            res["rows"][key] = row
            pvals[key] = p
            print(f"{key:16s} sel {row['selection'].get('sharpe')} (h1 {row['half1']} h2 {row['half2']}) 11m {row['test'].get('sharpe')} 3m {row['last3m'].get('total_pct')}% "
                  f"| p {p:.3f} | corr {row['corr_crowd_sel']} | blend {row['blend_sel_sharpe']} (M {row['M_sel_sharpe']}) | active {row['active_share']} | {row['yearly']}", flush=True)
    if series_only:
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(series).to_parquet(out / "spot_whales_series.parquet")
        return
    keys = sorted(pvals, key=pvals.get)
    run = 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * pvals[k]))
        r = res["rows"][k]
        r["holm_p"] = round(run, 3)
        r["accepted"] = bool(r["selection"].get("sharpe", -9) >= 0.7 and r["half1"] > 0 and r["half2"] > 0 and r["test"].get("sharpe", -9) > 0
                             and r["shift_p"] <= 0.05 and run <= 0.10 and r["corr_crowd_sel"] < 0.3 and r["blend_sel_sharpe"] > r["M_sel_sharpe"])
    res["accepted"] = [k for k, v in res["rows"].items() if v["accepted"]]
    print("accepted", res["accepted"], flush=True)
    parts = []
    for s in ca.REF:
        a = feats[(s, "spot", 24)]["w10"] * np.sign(lab.w[s]).replace(0, np.nan)
        mlt = sr.m2(pct(a), sr.CENTER["thr"], sr.CENTER["mults"])
        n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * mlt, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        parts.append(s20.win(n, sr.START, sr.END))
    x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
    p = s20.periods(x)
    Mp = res["M"]
    res["layer"]["W10_aligned"] = dict(**p, accepted=bool(p["selection"]["sharpe"] >= Mp["selection"]["sharpe"] + 0.05 and p["test"]["sharpe"] >= Mp["test"]["sharpe"] + 0.05),
                                       yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
    print("layer W10_aligned", res["layer"]["W10_aligned"]["selection"].get("sharpe"), res["layer"]["W10_aligned"]["test"].get("sharpe"), res["layer"]["W10_aligned"]["accepted"],
          res["layer"]["W10_aligned"]["yearly"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "spot_whales_c3.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
