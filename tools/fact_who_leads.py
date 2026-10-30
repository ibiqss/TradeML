"""Fact 1 (descriptive): does retail positioning lead or follow price? Plan analysis/reports/facts_20261031/PLAN_F1_who_leads.md.
Usage: python tools/fact_who_leads.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import research_core as rc  # noqa: E402

SNAP = ROOT / "data/snapshots/refresh_20261014"
HOUR = pd.Timedelta(hours=1)
PAST = (1, 4, 24, 72, 168)


def frame(s, grid):
    k = pd.read_parquet(SNAP / f"historical/{s}USDT_1h.parquet", columns=["timestamp", "close"])
    k.index = cc._utc(k["timestamp"]) + HOUR
    c = k[~k.index.duplicated(keep="last")]["close"].astype(float).reindex(grid)
    m = pd.read_parquet(SNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "count_long_short_ratio"])
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    ratio = cc.known(m["count_long_short_ratio"].astype(float).dropna().sort_index(), grid)
    return pd.DataFrame(dict(lr=np.log(c).diff(), lratio=np.log(ratio), z=cc.z(ratio)), index=grid)


def block_ci(x, y, days, rng, block=10, draws=1000):
    """90 % CI of corr(x, y) by resampling blocks of `block` consecutive decision days."""
    n = len(x)
    starts = np.arange(0, max(1, n - block))
    out = []
    for _ in range(draws):
        idx = np.concatenate([np.arange(s, min(n, s + block)) for s in rng.choice(starts, n // block + 1)])[:n]
        out.append(np.corrcoef(x[idx], y[idx])[0, 1])
    return [round(float(np.quantile(out, .05)), 3), round(float(np.quantile(out, .95)), 3)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261031)
    grid = pd.date_range(rc.SEL0 - pd.Timedelta(days=120), rc.END, freq="h", tz="UTC")
    res = dict(schema_version="fact_who_leads_v1", period=[str(rc.SEL0.date()), str(rc.END.date())], coins={}, pooled={})
    pooled = []
    for s in ("BTC", "ETH", "SOL"):
        f = frame(s, grid)
        f = f[f.index >= rc.SEL0]
        dr = f["lratio"].diff()
        # 1. lead-lag, hourly and daily
        hourly = {str(k): round(float(dr.corr(f["lr"].shift(-k))), 4) for k in range(-48, 49)}
        d = f[f.index.hour == 0]
        ddr, dlr = d["lratio"].diff(), np.log(np.exp(f["lr"].fillna(0).cumsum())[f.index.hour == 0]).diff()
        daily = {str(k): round(float(ddr.corr(dlr.shift(-k))), 4) for k in range(-7, 8)}
        # 2. reaction share: 24 h ratio change on past returns
        X = pd.concat({f"r{h}": f["lr"].rolling(h).sum() for h in PAST}, axis=1)  # returns over the past h hours, known at t
        y = f["lratio"].diff(24)
        D = pd.concat([y.rename("y"), X], axis=1).dropna().iloc[::24]  # one row per day, non-overlapping
        A = np.column_stack([np.ones(len(D)), D[[f"r{h}" for h in PAST]].to_numpy()])
        beta, *_ = np.linalg.lstsq(A, D["y"].to_numpy(), rcond=None)
        fit = A @ beta
        r2 = 1 - np.var(D["y"].to_numpy() - fit) / np.var(D["y"].to_numpy())
        # 3. decomposition of the z level at 00:00 into the past-price part and the residual; correlation with the next 24 h return
        Z = pd.concat([f["z"].rename("z"), X], axis=1)
        Z["fwd"] = f["lr"].rolling(24).sum().shift(-24)
        Z = Z[Z.index.hour == 0].dropna()
        B = np.column_stack([np.ones(len(Z)), Z[[f"r{h}" for h in PAST]].to_numpy()])
        bz, *_ = np.linalg.lstsq(B, Z["z"].to_numpy(), rcond=None)
        Z["z_price"] = B @ bz
        Z["z_resid"] = Z["z"] - Z["z_price"]
        zr2 = 1 - Z["z_resid"].var() / Z["z"].var()
        comp = {c: dict(corr=round(float(Z[c].corr(Z["fwd"])), 4), ci90=block_ci(Z[c].to_numpy(), Z["fwd"].to_numpy(), Z.index, rng)) for c in ("z", "z_price", "z_resid")}
        pooled.append(Z.assign(symbol=s))
        res["coins"][s] = dict(hourly_lead_lag=hourly, daily_lead_lag=daily,
                               reaction=dict(r2_24h_change_on_past_returns=round(float(r2), 3), coef=dict(zip(["const", *[f"r{h}h" for h in PAST]], [round(float(b), 3) for b in beta])), days=len(D)),
                               z_level_r2_on_past_returns=round(float(zr2), 3), next_24h_corr=comp)
        top = sorted(hourly.items(), key=lambda kv: -abs(kv[1]))[:4]
        print(s, "hourly strongest lags", top, "| daily", {k: v for k, v in daily.items() if k in ("-2", "-1", "0", "1", "2")}, flush=True)
        print("   R2 24h ratio change ~ past returns", round(float(r2), 3), "coef", res["coins"][s]["reaction"]["coef"], flush=True)
        print("   z level R2 on past returns", round(float(zr2), 3), "| next 24h corr", comp, flush=True)
    P = pd.concat(pooled)
    res["pooled"] = {c: dict(corr=round(float(P[c].corr(P["fwd"])), 4), ci90=block_ci(P[c].to_numpy(), P["fwd"].to_numpy(), P.index, rng)) for c in ("z", "z_price", "z_resid")}
    print("pooled next 24h corr", res["pooled"], flush=True)
    (out / "fact_who_leads.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
