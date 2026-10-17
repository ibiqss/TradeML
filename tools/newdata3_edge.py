"""Net Fed liquidity, Bitfinex margin whales and the Korean premium: independent daily rules and CROWD layers.

Plan: analysis/reports/crowd_risk_20261015/PLAN_newdata3.md (written while the data was downloading, before any result).
Usage: python tools/newdata3_edge.py OUT_DIR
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

SNAP = ROOT / "data/snapshots/newdata3_20261017"
HOLM_M = 10  # planned standalone tests (Holm over all of them even when Bitfinex is run separately)


def asof(path, col, days, stale=pd.Timedelta(days=10)):
    f = pd.read_parquet(SNAP / path)
    s = pd.Series(f[col].astype(float).to_numpy(), index=pd.to_datetime(f["known_at"], utc=True)).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    kt = pd.Series(s.index, index=s.index)
    idx = s.index.union(days)
    v, k = s.reindex(idx).ffill().reindex(days), kt.reindex(idx).ffill().reindex(days)
    return v.where(days.to_series(index=days) - k <= stale)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    M = lab.p3(1, 0, 0, 0)
    Mp = s20.periods(M)
    msel = M[M.index < s20.SEL1]
    mh = (oe.sh(msel[msel.index < oe.HALF]), oe.sh(msel[msel.index >= oe.HALF]))
    nl = asof("fred/WALCL.parquet", "value", days) - asof("fred/WTREGEN.parquet", "value", days) - asof("fred/RRPONTSYD.parquet", "value", days, pd.Timedelta(days=5)) * 1000
    dnl = {L: nl - nl.shift(7 * L) for L in (4, 13)}
    fx = asof("fred/DEXKOUS.parquet", "value", days, pd.Timedelta(days=14))
    F = {}
    has_bf = all((SNAP / f"bitfinex/{s}_{k}_1h.parquet").exists() for s in ca.REF for k in ("long", "short"))
    for s in ca.REF:
        if has_bf:
            lo, sh_ = asof(f"bitfinex/{s}_long_1h.parquet", "value", days, pd.Timedelta(hours=2)), asof(f"bitfinex/{s}_short_1h.parquet", "value", days, pd.Timedelta(hours=2))
            share = lo / (lo + sh_)
        else:
            share = pd.Series(np.nan, index=days)
        krw = asof(f"upbit/KRW-{s}_1h.parquet", "close_krw", days, pd.Timedelta(hours=2))
        kp = krw / (fx * lab.fr[s]["close"].reindex(days)) - 1
        F[s] = dict(bf_share_z=oe.z90(share), bf_d7_z=oe.z90(share - share.shift(7)), kp_z=oe.z90(kp),
                    crowd=lab.fr[s]["global_ls_z"].rolling(24, min_periods=12).mean().reindex(days), coverage=dict(bf=float(share.notna().mean()), kp=float(kp.notna().mean())))
    print("coverage", {s: F[s]["coverage"] for s in ca.REF}, "| NL non-null", round(float(nl.notna().mean()), 2), flush=True)

    def book(sig, H):
        parts = []
        for s in ca.REF:
            w = sig[s].rolling(H, min_periods=1).mean() if H > 1 else sig[s]
            parts.append(s20.win(s20.alt_book(lab.fr[s], w.reindex(grid).to_numpy(), cv.COST), sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).mean(axis=1)

    def thr(z, d):
        return (d * np.sign(z)).where(z.abs() > 1, 0.0).fillna(0.0)

    RULES = {
        "LIQ_L4": (lambda s: (dnl[4],), lambda z: np.sign(z[0]).fillna(0.0)),
        "LIQ_L13": (lambda s: (dnl[13],), lambda z: np.sign(z[0]).fillna(0.0)),
        "BF_FOLLOW": (lambda s: (F[s]["bf_d7_z"],), lambda z: thr(z[0], +1)),
        "BF_SMART_DUMB": (lambda s: (F[s]["bf_share_z"], F[s]["crowd"]),
                          lambda z: pd.Series(np.where((z[0] > 1) & (z[1] < -0.5), 1.0, np.where((z[0] < -1) & (z[1] > 0.5), -1.0, 0.0)), index=days)),
        "KP_CONTRA": (lambda s: (F[s]["kp_z"],), lambda z: thr(z[0], -1)),
    }
    if not has_bf:  # Bitfinex not downloaded yet: run the other rules now, Bitfinex later (Holm still over all 10 planned tests)
        RULES = {k: v for k, v in RULES.items() if not k.startswith("BF_")}
    rng = np.random.default_rng(20261017)
    res = dict(schema_version="newdata3_edge_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=Mp, M_halves=[round(v, 2) for v in mh], rows={}, layers={})
    pvals = {}
    for name, (getz, rule) in RULES.items():
        Z = {s: getz(s) for s in ca.REF}
        for H in (1, 3):
            x = book({s: rule(Z[s]) for s in ca.REF}, H)
            sel = x[x.index < s20.SEL1]
            null = []
            for _ in range(500):
                k = int(rng.integers(90, len(days) - 90))
                zs = {s: (pd.Series(np.roll(Z[s][0].to_numpy(), k), index=days),) + tuple(Z[s][1:]) for s in ca.REF}
                xn = book({s: rule(zs[s]) for s in ca.REF}, H)
                null.append(oe.sh(xn[xn.index < s20.SEL1]))
            p = float(np.mean(np.array(null) >= oe.sh(sel)))
            comb = 0.7 * msel / msel.std() + 0.3 * sel / sel.std() if sel.std() > 0 else msel
            key = f"{name}|H{H}"
            row = dict(**s20.periods(x), half1=round(oe.sh(sel[sel.index < oe.HALF]), 2), half2=round(oe.sh(sel[sel.index >= oe.HALF]), 2), shift_p=round(p, 3),
                       corr_crowd_sel=round(float(pd.concat([sel, msel], axis=1).corr().iloc[0, 1]), 2), blend_sel_sharpe=round(oe.sh(comb), 2), M_sel_sharpe=round(oe.sh(msel), 2),
                       active_share=round(float(np.mean([(rule(Z[s]) != 0).mean() for s in ca.REF])), 2), yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
            res["rows"][key] = row
            pvals[key] = p
            print(f"{key:18s} sel {row['selection'].get('sharpe')} (h1 {row['half1']} h2 {row['half2']}) 11m {row['test'].get('sharpe')} 3m {row['last3m'].get('total_pct')}% "
                  f"| p {p:.3f} | corr {row['corr_crowd_sel']} | blend {row['blend_sel_sharpe']} | active {row['active_share']} | {row['yearly']}", flush=True)
    keys = sorted(pvals, key=pvals.get)
    run = 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (HOLM_M - i) * pvals[k]))
        r = res["rows"][k]
        r["holm_p"] = round(run, 3)
        r["accepted"] = bool(r["selection"].get("sharpe", -9) >= 0.7 and r["half1"] > 0 and r["half2"] > 0 and r["test"].get("sharpe", -9) > 0
                             and r["shift_p"] <= 0.05 and run <= 0.10 and r["corr_crowd_sel"] < 0.3 and r["blend_sel_sharpe"] > r["M_sel_sharpe"])
    res["accepted"] = [k for k, v in res["rows"].items() if v["accepted"]]
    print("standalone accepted", res["accepted"], flush=True)

    def layered(mult_of):
        parts = []
        for s in ca.REF:
            n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * mult_of(s), pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        return x * (msel.std() / x[x.index < s20.SEL1].std())

    def regime(L):
        def f(s):
            r, side = np.sign(dnl[L]).fillna(0.0), np.sign(lab.w[s])
            return pd.Series(np.where(r * side > 0, 1.5, np.where(r * side < 0, 0.5, 1.0)), index=days)
        return f

    LAYERS = {"LIQ_REG_L4": regime(4), "LIQ_REG_L13": regime(13),
              "BF_ALIGN": lambda s: sr.m2(pct(F[s]["bf_d7_z"] * np.sign(lab.w[s]).replace(0, np.nan)), sr.CENTER["thr"], sr.CENTER["mults"]),
              "KP_ALIGN": lambda s: sr.m2(pct(-F[s]["kp_z"] * np.sign(lab.w[s]).replace(0, np.nan)), sr.CENTER["thr"], sr.CENTER["mults"])}
    for name, fn in LAYERS.items():
        if name == "BF_ALIGN" and not has_bf:
            continue
        x = layered(fn)
        p = s20.periods(x)
        sel = x[x.index < s20.SEL1]
        h = (oe.sh(sel[sel.index < oe.HALF]), oe.sh(sel[sel.index >= oe.HALF]))
        ok = bool(p["selection"]["sharpe"] >= Mp["selection"]["sharpe"] + 0.05 and p["test"]["sharpe"] >= Mp["test"]["sharpe"] + 0.05 and h[0] >= mh[0] and h[1] >= mh[1])
        res["layers"][name] = dict(**p, halves=[round(v, 2) for v in h], accepted=ok, yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        print(f"layer {name:12s} sel {p['selection']['sharpe']} (h {res['layers'][name]['halves']}) 11m {p['test']['sharpe']} dd {p['selection']['max_dd_pct']} "
              f"| accepted {ok} | {res['layers'][name]['yearly']} (M halves {res['M_halves']})", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("newdata3_edge.json" if has_bf else "newdata3_edge_fred_upbit.json")).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
