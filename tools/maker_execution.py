"""Maker-execution re-test of the sub-cost decision-frequency cells (same decisions; T20 / T12 / conservative MAKER fills).

Plan: analysis/strategy_factory/ideas/maker_execution_20261014/PLAN.md (commit d76ba4e7), written before results.
Previously inspected history; descriptive / discovery only.
Usage: python tools/maker_execution.py OUT_DIR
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
import decision_frequency as dfq  # noqa: E402
import intraday_engine as ie  # noqa: E402

DF_JSON = ROOT / "analysis/strategy_factory/ideas/decision_frequency_20261014/decision_frequency.json"
HALF = pd.Timestamp("2024-07-01", tz="UTC")
THROUGH = 1e-4
MAKER_FEE, TAKER_SIDE = 0.0002, 0.0006  # per side; taker = 5 bps fee + 1 bps slippage
WIN = 12  # 60 minutes of 5m bars
SEED = 20261014


def cells():
    r = json.loads(DF_JSON.read_text(encoding="utf-8"))
    out = []
    for k, v in r["cells"].items():
        F, feat, h = k.split("|")
        F, h = int(F[:-1]), int(h[:-1])
        if (v["ci90"][0] > 0 or v["ci90"][1] < 0) and v["same_sign_halves"] and h <= 168:
            direction = float(np.sign(v["half1"])) if v.get("half1") else float(np.sign(v["ic"]))
            out.append(dict(key=k, F=F, feat=feat, h=h, direction=direction or 1.0, df_net_bps=v["economics_direction_from_half1"].get("net_bps")))
    return out


def windows(s):
    f = ie.load(s, crowd=False)
    lo, hi, cl = f["low"], f["high"], f["close"]
    fmin = lo[::-1].rolling(WIN, min_periods=WIN).min()[::-1]
    fmax = hi[::-1].rolling(WIN, min_periods=WIN).max()[::-1]
    c60 = cl.shift(-(WIN - 1))
    return pd.DataFrame(dict(fmin=fmin, fmax=fmax, c60=c60))


def trades_for(cell, per_coin, win):
    F, feat, h, direction = cell["F"], cell["feat"], cell["h"], cell["direction"]
    step = h // F
    wn = int(365 * 24 / F)
    rows = []
    for s, d in per_coin[F].items():
        pct = d[feat].rolling(wn, min_periods=max(10, wn // 4)).rank(pct=True)
        pos = np.where(pct >= 2 / 3, 1.0, np.where(pct <= 1 / 3, -1.0, 0.0)) * direction
        x = pd.DataFrame(dict(pos=pos, fwd=d[f"fwd_{h}"], fund=d[f"fund_{h}"], close=d["close"]), index=d.index).dropna().iloc[::step]
        x = x[x["pos"] != 0].copy()
        w = win[s]
        ent = w.reindex(x.index)  # 5m bars opening at the decision time t (= hour close)
        ext = w.reindex(x.index + pd.Timedelta(hours=h))
        P = x["close"].to_numpy()
        Px = P * np.exp(x["fwd"].to_numpy())
        p = x["pos"].to_numpy()
        e_fill = np.where(p > 0, ent["fmin"].to_numpy() < P * (1 - THROUGH), ent["fmax"].to_numpy() > P * (1 + THROUGH))
        e_fill &= ent["fmin"].notna().to_numpy()
        x_fill = np.where(p > 0, ext["fmax"].to_numpy() > Px * (1 + THROUGH), ext["fmin"].to_numpy() < Px * (1 - THROUGH))
        x_px = np.where(x_fill, Px, ext["c60"].to_numpy())
        x_cost = np.where(x_fill, MAKER_FEE, TAKER_SIDE)
        ok_exit = ~np.isnan(x_px)
        gross_t = p * (Px / P - 1)
        fund = p * x["fund"].to_numpy()
        maker = np.where(e_fill & ok_exit, p * (x_px / P - 1) - MAKER_FEE - x_cost - fund, 0.0)
        rows.append(pd.DataFrame(dict(symbol=s, pos=p, T20=gross_t - 0.002 - fund, T12=gross_t - 2 * TAKER_SIDE - fund,
                                      filled=e_fill & ok_exit, exit_maker=x_fill, MAKER=maker), index=x.index))
    return pd.concat(rows).sort_index()


def boot_ci(t, col, rng, draws=1000):
    blk = ((t.index - t.index.min()).days // 30).to_numpy()
    groups = [t[col].to_numpy()[blk == b] for b in np.unique(blk)]
    out = []
    for _ in range(draws):
        pick = rng.integers(0, len(groups), len(groups))
        v = np.concatenate([groups[i] for i in pick])
        out.append(v.mean())
    return [round(float(np.quantile(out, .05)) * 1e4, 1), round(float(np.quantile(out, .95)) * 1e4, 1)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    cl = cells()
    hf = {s: dfq.hourly(s) for s in ie.SYMBOLS}
    per_coin = {F: {s: dfq.decisions(hf[s], F) for s in ie.SYMBOLS} for F in sorted({c["F"] for c in cl})}
    win = {s: windows(s) for s in ie.SYMBOLS}
    res = dict(schema_version="maker_execution_v1", plan_commit="d76ba4e7", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", cells={})
    for c in cl:
        t = trades_for(c, per_coin, win)
        f = t[t["filled"]]
        h2 = t[t.index >= HALF]
        f2 = h2[h2["filled"]]
        f1 = f[f.index < HALF]
        r = dict(decisions=int(len(t)), fill_rate=round(float(t["filled"].mean()), 3), exit_maker_share=round(float(f["exit_maker"].mean()), 3) if len(f) else None,
                 df_net_bps_reported=c["df_net_bps"],
                 T20_per_decision=round(float(t["T20"].mean() * 1e4), 1), T12_per_decision=round(float(t["T12"].mean() * 1e4), 1),
                 MAKER_per_decision=round(float(t["MAKER"].mean() * 1e4), 1),
                 MAKER_per_trade=round(float(f["MAKER"].mean() * 1e4), 1) if len(f) else None,
                 MAKER_per_trade_ci90=boot_ci(f, "MAKER", rng) if len(f) > 30 else None,
                 MAKER_per_trade_half1=round(float(f1["MAKER"].mean() * 1e4), 1) if len(f1) else None,
                 MAKER_per_trade_half2=round(float(f2["MAKER"].mean() * 1e4), 1) if len(f2) else None,
                 adverse_selection=dict(T12_filled=round(float(f["T12"].mean() * 1e4), 1) if len(f) else None,
                                        T12_missed=round(float(t.loc[~t["filled"], "T12"].mean() * 1e4), 1) if (~t["filled"]).any() else None),
                 by_symbol={s: round(float(g.loc[g["filled"], "MAKER"].mean() * 1e4), 1) for s, g in t.groupby("symbol")})
        ci = r["MAKER_per_trade_ci90"]
        r["maker_viable"] = bool(r["MAKER_per_trade"] is not None and r["MAKER_per_trade"] > 0 and ci and ci[0] > 0 and (r["MAKER_per_trade_half1"] or -1) > 0
                                 and (r["MAKER_per_trade_half2"] or -1) > 0 and r["fill_rate"] >= 0.5)
        res["cells"][c["key"]] = r
        print(f"{c['key']:22s} n {r['decisions']:6d} fill {r['fill_rate']:.2f} T20 {r['T20_per_decision']:+6.1f} (df {c['df_net_bps']}) T12 {r['T12_per_decision']:+6.1f} "
              f"MAKER/dec {r['MAKER_per_decision']:+6.1f} /trade {r['MAKER_per_trade']} ci {ci} h1 {r['MAKER_per_trade_half1']} h2 {r['MAKER_per_trade_half2']} "
              f"adv {r['adverse_selection']} viable {r['maker_viable']}", flush=True)
    res["maker_viable"] = [k for k, v in res["cells"].items() if v["maker_viable"]]
    out.mkdir(parents=True, exist_ok=True)
    (out / "maker_execution.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("viable", res["maker_viable"])


if __name__ == "__main__":
    main()
