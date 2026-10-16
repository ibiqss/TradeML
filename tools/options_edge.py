"""Independent daily edges from full Deribit option flow (H1-H7) and option-flow sizing of CROWD (3A).

Plan: analysis/reports/crowd_risk_20261015/PLAN_options_edge.md (written before results).
Usage: python tools/options_edge.py OUT_DIR
"""
from __future__ import annotations

import json
import math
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
from crowd_sizing import pct  # noqa: E402

FEAT = ROOT / "analysis/strategy_factory/ideas/options_full_20261016"
HALF = pd.Timestamp("2024-01-01", tz="UTC")
HYP = dict(H1_FLOW=("flow", 3, +1), H2_BLOCK=("block_flow", 3, +1), H3_BIG=("big_flow", 3, +1), H4_SKEW=("skew25", 1, +1),
           H5_PUTDEM=("put_demand", 1, +1), H6_PCR=("pcr", 1, +1), H7_VRP=("vrp", 1, +1))
# sign convention: signal = direction * sign(z) when |z| > 1; for contrarian fear measures (skew, put demand, pcr) high fear -> long, so +1;
# for flows (continuation) high bought delta -> long, so +1; VRP high -> long, +1.


def sh(x):
    x = x.dropna()
    return float(x.mean() / x.std() * math.sqrt(365)) if len(x) > 30 and x.std() > 0 else float("nan")


def z90(x):
    return (x - x.rolling(90, min_periods=60).mean()) / x.rolling(90, min_periods=60).std()


def features(cur, close_daily):
    d = pd.read_parquet(FEAT / f"{cur}_options_daily.parquet")
    d.index = pd.to_datetime(d["known_at"], utc=True)  # value usable at the 00:00 decision of known_at
    rv = np.log(close_daily).diff().rolling(30, min_periods=20).std() * math.sqrt(365)  # close at t (00:00) known at t
    d["vrp"] = d["atm_iv"] - rv.reindex(d.index)
    return d


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    M = lab.p3(1, 0, 0, 0)
    close = {s: lab.fr[s]["close"].reindex(days) for s in ca.REF}
    F = {"BTC": features("BTC", close["BTC"]), "ETH": features("ETH", close["ETH"])}
    F["SOL"] = features("BTC", close["BTC"])
    rng = np.random.default_rng(20261016)
    res = dict(schema_version="options_edge_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=s20.periods(M), standalone={}, layer={})

    def zfeat(s, col, agg):
        x = F[s][col].reindex(days)
        return z90(x.rolling(agg, min_periods=agg).sum() if agg > 1 else x)

    def book_from_signal(sig_by_coin, H, coins=("BTC", "ETH")):
        parts = []
        for s in coins:
            w = sig_by_coin[s].rolling(H, min_periods=1).mean() if H > 1 else sig_by_coin[s]
            parts.append(s20.win(s20.alt_book(lab.fr[s], w.reindex(grid).to_numpy(), cv.COST), sr.START, sr.END))  # alt_book holds the 00:00 value 24h
        return pd.concat(parts, axis=1).fillna(0).mean(axis=1)

    def signal(zz, d):
        return (d * np.sign(zz)).where(zz.abs() > 1, 0.0).fillna(0.0)

    pvals = {}
    for name, (col, agg, d) in HYP.items():
        zs = {s: zfeat(s, col, agg) for s in ca.REF}
        for H in (1, 3):
            sig = {s: signal(zs[s], d) for s in ca.REF}
            x = book_from_signal(sig, H)
            sel, test = x[x.index < s20.SEL1], x[x.index >= s20.SEL1]
            h1, h2 = sel[sel.index < HALF], sel[sel.index >= HALF]
            null = []
            for _ in range(500):
                sz = {}
                for s in ("BTC", "ETH"):
                    v = zs[s].to_numpy()
                    k = int(rng.integers(90, len(v) - 90))
                    sz[s] = signal(pd.Series(np.roll(v, k), index=days), d)
                xn = book_from_signal(sz, H)
                null.append(sh(xn[xn.index < s20.SEL1]))
            p = float(np.mean(np.array(null) >= sh(sel)))
            corr = float(pd.concat([sel, M[M.index < s20.SEL1]], axis=1).corr().iloc[0, 1])
            msel = M[M.index < s20.SEL1]
            comb = 0.7 * msel / msel.std() + 0.3 * sel / sel.std() if sel.std() > 0 else msel
            sol = book_from_signal(sig, H, coins=("SOL",))
            key = f"{name}|H{H}"
            row = dict(**s20.periods(x), sharpe_half1=round(sh(h1), 2), sharpe_half2=round(sh(h2), 2), shift_p=round(p, 3),
                       corr_with_crowd_sel=round(corr, 2), combined_sel_sharpe_70_30=round(sh(comb), 2), M_sel_sharpe=round(sh(msel), 2),
                       active_share=round(float((sig["BTC"] != 0).mean()), 2), sol_with_btc_features=s20.periods(sol))
            pvals[key] = p
            res["standalone"][key] = row
            print(f"{key:13s} sel {row['selection'].get('sharpe')} (h1 {row['sharpe_half1']} h2 {row['sharpe_half2']}) 11m {row['test'].get('sharpe')} "
                  f"3m {row['last3m'].get('total_pct')}% | p {p:.3f} | corr CROWD {row['corr_with_crowd_sel']} | +30% to CROWD sel {row['combined_sel_sharpe_70_30']} "
                  f"(M {row['M_sel_sharpe']}) | active {row['active_share']}", flush=True)
    keys = sorted(pvals, key=pvals.get)
    m = len(keys)
    holm, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        holm[k] = round(run, 3)
    for k, row in res["standalone"].items():
        row["holm_p"] = holm[k]
        sel = row["selection"]
        row["accepted"] = bool(sel.get("sharpe", -9) >= 0.7 and row["sharpe_half1"] > 0 and row["sharpe_half2"] > 0 and row["test"].get("sharpe", -9) > 0
                               and row["shift_p"] <= 0.05 and holm[k] <= 0.10 and row["corr_with_crowd_sel"] < 0.3
                               and row["combined_sel_sharpe_70_30"] > row["M_sel_sharpe"])
    res["standalone_accepted"] = [k for k, v in res["standalone"].items() if v["accepted"]]
    print("standalone accepted", res["standalone_accepted"], "| holm", holm, flush=True)

    # 3A — option flow as a CROWD sizing layer
    Mst = res["M"]
    for name in ("H1_FLOW", "H2_BLOCK", "H3_BIG", "H5_PUTDEM", "H4_SKEW"):
        col, agg, _ = HYP[name]
        parts = []
        for s in ca.REF:
            a = zfeat(s, col, agg) * np.sign(lab.w[s]).replace(0, np.nan)
            mlt = sr.m2(pct(a), sr.CENTER["thr"], sr.CENTER["mults"])
            n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * mlt, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        p = s20.periods(x)
        ok = bool(p["selection"]["sharpe"] >= Mst["selection"]["sharpe"] + 0.05 and p["test"]["sharpe"] >= Mst["test"]["sharpe"] + 0.05)
        res["layer"][name] = dict(**p, accepted=ok, yearly={str(y): round(sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        print(f"3A {name:10s} sel {p['selection'].get('sharpe')} 11m {p['test'].get('sharpe')} 3m {p['last3m'].get('total_pct')}% | accepted {ok} | yearly {res['layer'][name]['yearly']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "options_edge.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
