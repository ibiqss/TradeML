"""Coin characteristics vs CROWD selection Sharpe (crowd_multicoin addendum 3). Traits use selection-window data only.

Plan: analysis/strategy_factory/ideas/crowd_multicoin_20261015/PLAN.md, addendum 3 (commit 92aac870), written before full results.
Usage: python tools/crowd_coin_traits.py RESULTS_JSON OUT_JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF_SNAP = ROOT / "data/snapshots/refresh_20261014"
SNAPS = (ROOT / "data/snapshots/xcoins14_20261015", ROOT / "data/snapshots/xcoins_20261013", ROOT / "data/snapshots/xcoinsC_20261015")
SEL = (pd.Timestamp("2022-03-01"), pd.Timestamp("2025-11-01"))
TRAITS = ("log_volume", "log_oi", "oi_to_volume", "crowd_long_tilt", "crowd_move")
RULES = ("BASE", "BTCSIG_BTCREG")
SEED = 20261015


def paths(s):
    if s in ("BTC", "ETH", "SOL"):
        return REF_SNAP / f"historical/{s}USDT_1h.parquet", REF_SNAP / f"futures_context/{s}USDT_metrics_5m.parquet"
    for snap in SNAPS:
        k = snap / f"{s}USDT_klines_1h.parquet"
        if k.exists() and (snap / f"{s}USDT_metrics_5m.parquet").exists():
            return k, snap / f"{s}USDT_metrics_5m.parquet"
    return None, None


def traits(s):
    kp, mp = paths(s)
    k = pd.read_parquet(kp, columns=["timestamp", "quote_volume"])
    t = pd.to_datetime(k["timestamp"]).dt.tz_localize(None) if getattr(pd.to_datetime(k["timestamp"]).dt, "tz", None) else pd.to_datetime(k["timestamp"])
    k = k.assign(t=t)
    k = k[(k["t"] >= SEL[0]) & (k["t"] < SEL[1])]
    vol = k.groupby(k["t"].dt.floor("D"))["quote_volume"].sum()
    m = pd.read_parquet(mp, columns=["create_time", "sum_open_interest_value", "count_long_short_ratio"])
    m["t"] = pd.to_datetime(m["create_time"])
    m = m[(m["t"] >= SEL[0]) & (m["t"] < SEL[1])].set_index("t").sort_index()
    oi = m["sum_open_interest_value"].astype(float).resample("1D").median()
    ls = m["count_long_short_ratio"].astype(float).dropna()
    lsh = ls.resample("1h").last().dropna()
    return dict(log_volume=float(np.log(vol.median())), log_oi=float(np.log(oi.median())),
                oi_to_volume=float((oi / vol.reindex(oi.index)).median()), crowd_long_tilt=float(ls.median()),
                crowd_move=float(np.log(lsh).diff(24).std()))


def spearman_perm(x, y, rng, draws=10000):
    x, y = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(x, y)[0, 1])
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(draws)])
    return rho, float((np.abs(null) >= abs(rho)).mean())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res_in = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    rows = {}
    for s, c in res_in["coins"].items():
        r = traits(s)
        for rule in RULES:
            v = c["variants"].get(rule) or (c["variants"]["BASE"] if s in ("BTC", "ETH", "SOL") else None)  # BTC signal on BTC/ETH/SOL = own BASE
            r[f"sharpe_{rule}"] = v["selection"].get("sharpe") if v else None
        rows[s] = r
    df = pd.DataFrame(rows).T
    tests = {}
    for rule in RULES:
        d = df.dropna(subset=[f"sharpe_{rule}"])
        for tr in TRAITS:
            rho, p = spearman_perm(d[tr].astype(float), d[f"sharpe_{rule}"].astype(float), rng)
            tests[f"{tr}|{rule}"] = dict(n=int(len(d)), rho=round(rho, 3), p_perm=round(p, 4))
    ps = sorted(tests.items(), key=lambda kv: kv[1]["p_perm"])
    m = len(ps)
    running = 0.0
    for i, (k, v) in enumerate(ps):
        running = max(running, min(1.0, (m - i) * v["p_perm"]))
        v["p_holm"] = round(running, 4)
        v["relationship"] = bool(v["p_holm"] <= 0.10)
    out = dict(schema_version="crowd_coin_traits_v1", plan="crowd_multicoin_20261015 addendum 3", source=sys.argv[1],
               partial=bool(res_in.get("partial_missing_coins")), coins=df.round(4).to_dict(orient="index"), tests=tests)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df.astype(float).round(3).sort_values("sharpe_BASE", ascending=False).to_string())
    for k, v in sorted(tests.items(), key=lambda kv: kv[1]["p_perm"]):
        print(f"{k:32s} n {v['n']:2d} rho {v['rho']:+.2f} p {v['p_perm']:.3f} holm {v['p_holm']:.3f}")


if __name__ == "__main__":
    main()
