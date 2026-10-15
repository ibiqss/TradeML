"""CROWD_MA200 and its variants on 14 extra coins + BTC/ETH/SOL: per-coin admission on the selection window, risk-matched portfolios.

Plan: analysis/strategy_factory/ideas/crowd_multicoin_20261015/PLAN.md (commit 57099fa8), written before results.
Previously inspected history; descriptive / discovery only.
Usage: python tools/crowd_multicoin.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import crowd_variants as cv  # noqa: E402  (sets combo_context_study paths to refresh_20261014)
import combo_context_study as cc  # noqa: E402

XSNAP = ROOT / "data/snapshots/xcoins14_20261015"
XBYBIT = ROOT / "data/snapshots/crowd_xex_bybit14_20261015"
XSNAP_OLD = ROOT / "data/snapshots/xcoins_20261013"  # fallback for group B (data through 2026-10-10) if the new download is incomplete
GROUP_A = ("AVAX", "LTC", "DOT", "NEAR", "BCH", "TRX", "ATOM", "ETC", "FIL")
GROUP_B = ("XRP", "BNB", "DOGE", "ADA", "LINK")
REF = ("BTC", "ETH", "SOL")
VARIANTS = ("BASE", "CONV", "Q0", "INVVOL", "Q0_CONV", "XF", "XF_INVVOL", "BTCSIG", "BTCSIG_BTCREG", "DUAL", "BTCSIG_BTCREG_INVVOL")
ALT_ONLY = ("BTCSIG", "BTCSIG_BTCREG", "DUAL", "BTCSIG_BTCREG_INVVOL")
PORT_VARIANTS = VARIANTS[:7]
SEL, TEST, L3 = cv.SEL, cv.TEST, cv.L3
HOUR = pd.Timedelta(hours=1)
LATE = pd.Timestamp("2022-06-01", tz="UTC")


def snap_of(s):
    for snap in (XSNAP, XSNAP_OLD):
        if all((snap / f"{s}USDT_{k}.parquet").exists() for k in ("klines_1h", "metrics_5m", "funding")):
            return snap
    return None


def new_frame(s, grid):
    snap = snap_of(s)
    k = pd.read_parquet(snap / f"{s}USDT_klines_1h.parquet")
    close = pd.Series(k["close"].astype(float).to_numpy(), index=cc._utc(k["timestamp"]) + HOUR).sort_index()
    close = close[~close.index.duplicated(keep="last")].reindex(grid)
    m = pd.read_parquet(snap / f"{s}USDT_metrics_5m.parquet")
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    glob = cc.known(m.sort_index()["count_long_short_ratio"].astype(float).dropna(), grid)
    fund = cc.funding_hourly(snap / f"{s}USDT_funding.parquet", grid)
    f = pd.DataFrame(dict(close=close, fund_hourly=fund, global_ls_z=cc.z(glob)), index=grid)
    p = XBYBIT / "bybit" / f"{s}USDT_account_ratio.parquet"
    f["bybit_z"] = cc.z(cv.xex.ratio_series(XBYBIT, "bybit", s, grid)[0]) if p.exists() else np.nan
    return f


def coin_book(f, fn, cost):
    w = pd.Series(fn(f), index=f.index)
    pos = w.where(f.index.hour == 0).ffill().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    r = held * f["close"].pct_change(fill_method=None).fillna(0.0) - held.diff().abs().fillna(0.0) * cost - held * f["fund_hourly"]
    g = held.abs()
    return pd.DataFrame(dict(net=r.groupby(r.index.floor("D")).sum(), gross=g.groupby(g.index.floor("D")).mean()))


def metrics(d, lo, hi):
    x = d[(d.index >= lo) & (d.index < hi)]
    r = x["net"]
    if len(r) < 30 or r.std() == 0:
        return dict(days=int(len(r)))
    eq = (1 + r).cumprod()
    yrs = len(r) / 365
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    dd = float((eq / eq.cummax() - 1).min())
    return dict(days=int(len(r)), total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), cagr_pct=round(float(cagr * 100), 1),
                sharpe=round(float(r.mean() / r.std() * math.sqrt(365)), 2), max_dd_pct=round(dd * 100, 1),
                calmar=round(float(cagr / abs(dd)), 2) if dd < 0 else None,
                without_best5_pct=round(float(((1 + r.drop(r.nlargest(5).index)).prod() - 1) * 100), 1),
                gross=round(float(x["gross"].mean()), 3),
                by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in r.groupby(r.index.year)})


def windows(d):
    return {p: metrics(d, *w) for p, w in (("selection", SEL), ("test", TEST), ("last3m", L3))}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, grid = cc.build()
    for s in REF:
        frames[s]["bybit_z"] = cc.z(cv.xex.ratio_series(cv.BYBIT, "bybit", s, grid)[0])
    missing, sources = [], {}
    allow = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--allow-missing=")), [])
    for s in GROUP_A + GROUP_B:
        if snap_of(s) is not None:
            frames[s] = new_frame(s, grid)
            sources[s] = snap_of(s).name
        else:
            missing.append(s)
    partial = bool(set(missing) - set(allow))
    V = cv.variants()
    btc_w = pd.Series(V["BASE"](frames["BTC"]), index=grid)
    for s, f in frames.items():
        f["btc_z"] = frames["BTC"]["global_ls_z"]

    def btcsig(f):
        side = cv.side_of(f["btc_z"].rolling(24, min_periods=12).mean().to_numpy())
        reg = cv.regime(f)
        return side * np.where(side * reg > 0, 1.0, 0.5)
    V["BTCSIG"] = btcsig
    V["BTCSIG_BTCREG"] = lambda f: btc_w.reindex(f.index).to_numpy()

    def dual(f):  # addendum 4.1
        s_btc = cv.side_of(f["btc_z"].rolling(24, min_periods=12).mean().to_numpy())
        s_own = cv.side_of(f["global_ls_z"].rolling(24, min_periods=12).mean().to_numpy())
        size = np.where(s_btc == 0, 0.0, np.where(s_own == s_btc, 1.0, np.where(s_own == 0, 0.5, 0.0)))
        reg = cv.regime(f)
        return s_btc * size * np.where(s_btc * reg > 0, 1.0, 0.5)
    V["DUAL"] = dual
    V["BTCSIG_BTCREG_INVVOL"] = lambda f: btc_w.reindex(f.index).to_numpy() * cv.invvol(f)  # addendum 4.2
    res = dict(schema_version="crowd_multicoin_v1", plan_commit="57099fa8", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY",
               data_through=str(cc.END), partial_missing_coins=missing, missing_allowed=allow, coin_sources=sources, coins={}, portfolios={})
    books = {}
    for s, f in frames.items():
        first_z = f["global_ls_z"].first_valid_index()
        has_bybit = bool(f["bybit_z"].notna().any())
        c = dict(group="REF" if s in REF else ("A" if s in GROUP_A else "B"), first_crowd_z=str(first_z), late_start=bool(first_z is None or first_z > LATE),
                 bybit=has_bybit, variants={})
        for k in VARIANTS:
            if (k.startswith("XF") and not has_bybit) or (k in ALT_ONLY and s in REF):
                continue
            b = coin_book(f, V[k], cv.COST)
            books[(s, k)] = b
            c["variants"][k] = windows(b)
        stress = coin_book(f, V["BASE"], 2 * cv.COST)
        c["base_selection_stress_20bps"] = metrics(stress, *SEL)
        bs = c["variants"]["BASE"]["selection"]
        for k in ("BTCSIG", "BTCSIG_BTCREG"):
            if k in c["variants"]:
                st = metrics(coin_book(f, V[k], 2 * cv.COST), *SEL)
                v = c["variants"][k]["selection"]
                c[f"admitted_{k}"] = bool(v.get("sharpe", -9) >= 0.7 and v.get("total_pct", -9) > 0 and st.get("total_pct", -9) > 0)
        c["admitted"] = bool(bs.get("sharpe", -9) >= 0.7 and bs.get("total_pct", -9) > 0 and c["base_selection_stress_20bps"].get("total_pct", -9) > 0)
        res["coins"][s] = c
        t = c["variants"]["BASE"]
        print(f"{s:5s} {c['group']} z from {str(first_z)[:10]} bybit {has_bybit} | BASE SEL {bs.get('total_pct')}% sh {bs.get('sharpe')} dd {bs.get('max_dd_pct')} "
              f"stress {c['base_selection_stress_20bps'].get('total_pct')} | TEST {t['test'].get('total_pct')}% sh {t['test'].get('sharpe')} | L3 {t['last3m'].get('total_pct')} "
              f"| XF_INVVOL SEL sh {c['variants'].get('XF_INVVOL', {}).get('selection', {}).get('sharpe')} TEST {c['variants'].get('XF_INVVOL', {}).get('test', {}).get('total_pct')} "
              f"| admitted {c['admitted']}", flush=True)
        for k in ("BTCSIG", "BTCSIG_BTCREG"):
            if k in c["variants"]:
                v = c["variants"][k]
                print(f"      {k:13s} SEL {v['selection'].get('total_pct')}% sh {v['selection'].get('sharpe')} dd {v['selection'].get('max_dd_pct')} | TEST {v['test'].get('total_pct')}% "
                      f"sh {v['test'].get('sharpe')} | L3 {v['last3m'].get('total_pct')} | admitted {c.get('admitted_' + k)}", flush=True)
    admitted = [s for s in frames if s not in REF and res["coins"][s]["admitted"]]
    if partial and "--force-partial" not in sys.argv:  # interim per-coin results only; portfolios wait for the full universe
        out.mkdir(parents=True, exist_ok=True)
        (out / "crowd_multicoin_partial.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print("PARTIAL: missing", missing, "| admitted so far", admitted)
        return
    sets = dict(P3=list(REF), PK=list(REF) + admitted, PALL=list(frames))
    res["admitted"] = admitted
    base_vol = None
    for name, coins in sets.items():
        for k in PORT_VARIANTS:
            have = [s for s in coins if (s, k) in books]
            if len(have) < len(coins):
                continue
            d = pd.concat([books[(s, k)][["net", "gross"]] for s in coins], axis=1, keys=coins)
            port = pd.DataFrame(dict(net=d.xs("net", axis=1, level=1).fillna(0.0).mean(axis=1), gross=d.xs("gross", axis=1, level=1).fillna(0.0).mean(axis=1)))
            sel = port[(port.index >= SEL[0]) & (port.index < SEL[1])]["net"]
            if base_vol is None:
                base_vol = sel.std()  # P3 / BASE first
            scale = float(base_vol / sel.std())
            pm = port.copy()
            pm["net"], pm["gross"] = port["net"] * scale, port["gross"] * scale
            corr = d.xs("net", axis=1, level=1)
            corr = corr[(corr.index >= SEL[0]) & (corr.index < SEL[1])].corr().to_numpy()
            mean_corr = float(corr[np.triu_indices_from(corr, 1)].mean()) if len(coins) > 1 else None
            res["portfolios"][f"{name}|{k}"] = dict(coins=coins, scale=round(scale, 3), mean_pair_corr_selection=round(mean_corr, 3) if mean_corr is not None else None,
                                                    risk_matched=windows(pm))
            r = res["portfolios"][f"{name}|{k}"]["risk_matched"]
            print(f"{name:4s} {k:10s} n {len(coins):2d} scale {scale:4.2f} corr {mean_corr:.2f} | SEL cagr {r['selection']['cagr_pct']} sh {r['selection']['sharpe']} "
                  f"dd {r['selection']['max_dd_pct']} calmar {r['selection']['calmar']} | TEST {r['test']['total_pct']}% sh {r['test']['sharpe']} dd {r['test']['max_dd_pct']} "
                  f"-best5 {r['test']['without_best5_pct']} | L3 {r['last3m']['total_pct']}", flush=True)
    from research.validation.staged_gates import newey_west_se
    p3_net = pd.concat([books[(s, "BASE")]["net"] for s in REF], axis=1).fillna(0.0).mean(axis=1)
    p3_calmar = res["portfolios"]["P3|BASE"]["risk_matched"]["selection"]["calmar"]

    def mixed(name, alts, alt_variant):
        """P3 (BASE) + alts traded with alt_variant, equal weight, risk-matched; alt leg vs P3 (addenda 2 and 4)."""
        if not alts:
            res["portfolios"][name] = dict(coins=list(REF), note="no alts qualified")
            print(name, "no alts qualified")
            return
        nets = [books[(s, "BASE")]["net"] for s in REF] + [books[(s, alt_variant)]["net"] for s in alts]
        gross = [books[(s, "BASE")]["gross"] for s in REF] + [books[(s, alt_variant)]["gross"] for s in alts]
        port = pd.concat(nets, axis=1).fillna(0.0).mean(axis=1)
        g = pd.concat(gross, axis=1).fillna(0.0).mean(axis=1)
        sel = port[(port.index >= SEL[0]) & (port.index < SEL[1])]
        scale = float(base_vol / sel.std())
        alt_leg = pd.concat([books[(s, alt_variant)]["net"] for s in alts], axis=1).fillna(0.0).mean(axis=1)
        reg = {}
        for p_name, (lo, hi) in (("selection", SEL), ("test", TEST), ("full", (SEL[0], TEST[1]))):
            y = alt_leg[(alt_leg.index >= lo) & (alt_leg.index < hi)]
            x = p3_net.reindex(y.index)
            b = float(np.cov(y, x)[0, 1] / np.var(x, ddof=1))
            e = y - b * x
            a = float(e.mean())
            se = newey_west_se(e.to_numpy(), lags=5)
            reg[p_name] = dict(corr=round(float(y.corr(x)), 3), beta=round(b, 3), alpha_pct_per_year=round(a * 365 * 100, 1),
                               alpha_t=round(a / se, 2) if se else None)
        r = windows(pd.DataFrame(dict(net=port * scale, gross=g * scale)))
        cal = r["selection"]["calmar"] or -9
        res["portfolios"][name] = dict(coins=list(REF) + list(alts), alt_variant=alt_variant, scale=round(scale, 3), risk_matched=r, alt_leg_vs_P3=reg,
                                       verdict=dict(calmar_vs_p3=round(cal / p3_calmar, 3), passes_10pct=bool(cal >= 1.10 * p3_calmar),
                                                    same_bet_scaled=bool(reg["selection"]["corr"] > 0.8 and (reg["selection"]["alpha_t"] or 0) < 2)))
        print(f"{name:9s} alts {alts} scale {scale:.2f} | SEL cagr {r['selection']['cagr_pct']} sh {r['selection']['sharpe']} dd {r['selection']['max_dd_pct']} "
              f"calmar {r['selection']['calmar']} | TEST {r['test']['total_pct']}% sh {r['test']['sharpe']} dd {r['test']['max_dd_pct']} -best5 {r['test']['without_best5_pct']} "
              f"| L3 {r['last3m']['total_pct']} | alt-vs-P3 sel {reg['selection']} test {reg['test']} | {res['portfolios'][name]['verdict']}", flush=True)

    alts_all = [s for s in frames if s not in REF]
    res["admitted_btc_signal"] = [s for s in alts_all if res["coins"][s].get("admitted_BTCSIG_BTCREG")]
    mixed("PB|BTCSIG", res["admitted_btc_signal"], "BTCSIG_BTCREG")          # addendum 2
    mixed("PD|DUAL", alts_all, "DUAL")                                         # addendum 4.1
    btc_d = frames["BTC"]["close"][frames["BTC"].index.hour == 0].pct_change()
    betas = {}
    for s in alts_all:
        a = frames[s]["close"][frames[s].index.hour == 0].pct_change()
        j = pd.concat([a, btc_d], axis=1, keys=["a", "b"]).dropna()
        j = j[(j.index >= SEL[0]) & (j.index < SEL[1])]
        betas[s] = float(np.cov(j["a"], j["b"])[0, 1] / np.var(j["b"], ddof=1))
    med = float(np.median(list(betas.values())))
    res["betas_selection"] = {k: round(v, 3) for k, v in betas.items()}
    mixed("PH|HIBETA", [s for s in alts_all if betas[s] >= med], "BTCSIG_BTCREG_INVVOL")   # addendum 4.2
    import crowd_coin_traits as ct
    tr = {s: ct.traits(s) for s in alts_all}
    mv, ov = np.median([t["crowd_move"] for t in tr.values()]), np.median([t["oi_to_volume"] for t in tr.values()])
    res["traits_alts"] = tr
    mixed("PT|TRAIT", [s for s in alts_all if tr[s]["crowd_move"] >= mv and tr[s]["oi_to_volume"] <= ov], "BASE")  # addendum 4.3 (partly data-inspired)
    rank = sorted([k for k in res["portfolios"] if "risk_matched" in res["portfolios"][k]], key=lambda k: (res["portfolios"][k]["risk_matched"]["selection"]["calmar"] or -9,
                                                    res["portfolios"][k]["risk_matched"]["selection"]["sharpe"]), reverse=True)
    best = rank[0]
    p3 = res["portfolios"]["P3|BASE"]["risk_matched"]["selection"]["calmar"]
    res["ranking_selection_calmar"] = rank
    res["selected"] = best
    res["add_paper_track"] = bool(best != "P3|BASE" and res["portfolios"][best]["risk_matched"]["selection"]["calmar"] >= 1.10 * p3)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_multicoin.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("admitted", admitted, "| top5", rank[:5], "| selected", best, "add", res["add_paper_track"])


if __name__ == "__main__":
    main()
