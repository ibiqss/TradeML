"""Money-flow timing, independent of CROWD: new money entering longs / shorts, forced exits, spot-led inflows (4h decisions).

Plan: analysis/reports/crowd_risk_20261015/PLAN_money_flow.md (written before results).
Usage: python tools/money_flow.py OUT_DIR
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
import combo_context_study as cc  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402

H1 = pd.Timedelta(hours=1)
COST = 0.001
STAB = ROOT / "data/snapshots/newdata_20261014/stablecoins/ALL_supply_daily.parquet"


def kl(path, grid):
    k = pd.read_parquet(path)
    k.index = pd.to_datetime(k["timestamp"], utc=True) + H1
    k = k[~k.index.duplicated(keep="last")].sort_index().reindex(grid)
    tb = k["taker_buy_quote_volume"] if "taker_buy_quote_volume" in k else k["taker_buy_volume"] * k["close"]
    return k, tb.astype(float)


def features(s, lab):
    grid = lab.grid
    f = lab.fr[s]
    k, tb = kl(ca.REFSNAP / f"historical/{s}USDT_1h.parquet", grid)
    sp, stb = kl(ca.REFSNAP / f"spot_historical/{s}USDT_1h.parquet", grid)
    qv, sqv = k["quote_volume"].astype(float), sp["quote_volume"].astype(float)
    qv4, sqv4 = qv.rolling(4, min_periods=4).sum(), sqv.rolling(4, min_periods=4).sum()
    hour = pd.Series(grid.hour, index=grid)
    base = qv4.groupby(hour).transform(lambda x: x.shift(1).rolling(30, min_periods=20).median())
    m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "sum_open_interest_value"])
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    oi_raw = m.sort_index()["sum_open_interest_value"].astype(float)
    oi = cc.known(oi_raw.where(oi_raw > 0).dropna(), grid)  # zero prints are exchange outages, not data (2026-10-23 audit U1)
    c = f["close"]
    r4 = np.log(c / c.shift(4))
    hi24, lo24 = k["high"].astype(float).shift(1).rolling(24, min_periods=20).max(), k["low"].astype(float).shift(1).rolling(24, min_periods=20).min()
    st = pd.read_parquet(STAB)
    sv = pd.Series(st["circulating_usd"].astype(float).to_numpy(), index=pd.to_datetime(st["timestamp"], utc=True))
    stab = (sv / sv.shift(14) - 1)
    stab.index = stab.index + pd.Timedelta(hours=25)  # day D known at D+1 01:00
    stab = stab.reindex(stab.index.union(grid)).ffill().reindex(grid)
    return pd.DataFrame(dict(
        close=c, fund=f["fund_hourly"], VR=qv4 / base, OIZ=cc.z(np.log(oi / oi.shift(4))), TB=tb.rolling(4, min_periods=4).sum() / qv4 - 0.5,
        STB=stb.rolling(4, min_periods=4).sum() / sqv4 - 0.5, SP=cc.z(sqv4 / qv4), R4=r4, R4Z=cc.z(r4),
        BRK=np.where(c > hi24, 1.0, np.where(c < lo24, -1.0, 0.0)), STAB=stab, TS=np.sign(f["tsmom"])), index=grid)


def signal(rule, F):
    if rule == "IN_LONG":
        return np.where((F.VR >= 2) & (F.OIZ >= 1) & (F.R4 > 0) & (F.BRK == 1) & (F.TB > 0) & (F.STB > 0), 1.0, 0.0)
    if rule == "IN_SHORT":
        return np.where((F.VR >= 2) & (F.OIZ >= 1) & (F.R4 < 0) & (F.BRK == -1) & (F.TB < 0) & (F.STB < 0), -1.0, 0.0)
    if rule == "OUT_FLUSH":
        return np.where((F.VR >= 2) & (F.OIZ <= -1.5) & (F.R4Z.abs() >= 2), -np.sign(F.R4), 0.0)
    if rule == "SPOT_LED":
        return np.where((F.SP >= 1.5) & (F.VR >= 1.5) & (np.sign(F.STB) == np.sign(F.R4)) & (F.R4 != 0), np.sign(F.R4), 0.0)
    raise KeyError(rule)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    grid = lab.grid
    M = lab.p3(1, 0, 0, 0)
    FE = {s: features(s, lab) for s in ca.REF}
    dec = (grid.hour % 4 == 0) & (grid >= sr.START) & (grid < sr.END - pd.Timedelta(hours=73))
    half = pd.Timestamp("2024-01-01", tz="UTC")
    sel1 = pd.Timestamp("2025-11-01", tz="UTC")
    rng = np.random.default_rng(20261018)
    res = dict(schema_version="money_flow_v1", status="PRE_REGISTERED", rows={})
    pvals = {}
    for rule in ("IN_LONG", "IN_SHORT", "OUT_FLUSH", "SPOT_LED"):
        for ctx in ("BASE", "MACRO", "TREND"):
            for Hh in (24, 72):
                trades = []
                pools = {}
                for s in ca.REF:
                    F = FE[s]
                    sig = pd.Series(signal(rule, F), index=grid)
                    if ctx == "MACRO":
                        sig = sig.where(((sig > 0) & (F.STAB > 0)) | ((sig < 0) & (F.STAB <= 0)), 0.0)
                    elif ctx == "TREND":
                        sig = sig.where(sig == F.TS, 0.0)
                    c = F["close"].to_numpy()
                    fcum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(F["fund"].to_numpy()))])
                    idx = np.where(dec)[0]
                    busy = -1

                    def net(i, side):
                        j = i + Hh
                        if not (np.isfinite(c[i]) and np.isfinite(c[j])):
                            return np.nan
                        return side * (c[j] / c[i] - 1) - side * (fcum[j + 1] - fcum[i + 1]) - 2 * COST
                    sv = sig.to_numpy()
                    for i in idx:
                        if sv[i] != 0 and i >= busy:
                            n = net(i, sv[i])
                            if np.isfinite(n):
                                trades.append(dict(coin=s, t=grid[i], side=sv[i], net=n))
                                busy = i + Hh
                    months = pd.Series(grid[idx].to_period("M"), index=idx)
                    pools[s] = (idx, months, net)
                T = pd.DataFrame(trades)
                key = f"{rule}|{ctx}|H{Hh}"
                if len(T) < 10:
                    res["rows"][key] = dict(trades=len(T))
                    continue
                sel = T[T.t < sel1]
                tst = T[T.t >= sel1]

                def tclust(x):
                    d = x.groupby(x.t.dt.floor("D"))["net"].mean()
                    return float(d.mean() / d.std() * math.sqrt(len(d))) if len(d) > 2 and d.std() > 0 else float("nan")
                obs = float(sel["net"].mean()) if len(sel) else float("nan")
                null = []
                for _ in range(300):
                    vals = []
                    for r in sel.itertuples():
                        idx, months, nf = pools[r.coin]
                        cand = idx[(months == pd.Period(r.t, "M")).to_numpy()]
                        if len(cand):
                            v = nf(int(rng.choice(cand)), r.side)
                            if np.isfinite(v):
                                vals.append(v)
                    null.append(np.mean(vals) if vals else np.nan)
                p = float(np.nanmean(np.array(null) >= obs)) if np.isfinite(obs) else 1.0
                book = (T.groupby(T.t.dt.floor("D"))["net"].sum() / 3).reindex(M.index).fillna(0.0)
                row = dict(trades=len(T), sel_trades=len(sel), sel_mean_bps=round(obs * 1e4, 1), sel_t=round(tclust(sel), 2),
                           half1_bps=round(float(sel[sel.t < half]["net"].mean() * 1e4), 1) if (sel.t < half).any() else None,
                           half2_bps=round(float(sel[sel.t >= half]["net"].mean() * 1e4), 1) if (sel.t >= half).any() else None,
                           test_trades=len(tst), test_mean_bps=round(float(tst["net"].mean() * 1e4), 1) if len(tst) else None,
                           hit=round(float((T["net"] > 0).mean()), 2), null_p=round(p, 3), corr_crowd=round(float(book.corr(M)), 2),
                           yearly_bps={str(y): round(float(T[T.t.dt.year == y]["net"].mean() * 1e4), 1) for y in range(2022, 2027) if (T.t.dt.year == y).any()})
                res["rows"][key] = row
                pvals[key] = p
                print(f"{key:24s} n {row['trades']:4d} (sel {row['sel_trades']}) | sel {row['sel_mean_bps']} bps t {row['sel_t']} (h {row['half1_bps']} / {row['half2_bps']}) "
                      f"| test {row['test_mean_bps']} bps (n {row['test_trades']}) | null p {row['null_p']} | corr {row['corr_crowd']} | {row['yearly_bps']}", flush=True)
    keys = sorted(pvals, key=pvals.get)
    run = 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (24 - i) * pvals[k]))
        r = res["rows"][k]
        r["holm"] = round(run, 3)
        r["accepted"] = bool(r["sel_trades"] >= 30 and r["sel_mean_bps"] > 0 and r["sel_t"] >= 2 and (r["half1_bps"] or -1) > 0 and (r["half2_bps"] or -1) > 0
                             and (r["test_mean_bps"] or -1) > 0 and r["null_p"] <= 0.05 and run <= 0.10)
    res["accepted"] = [k for k, v in res["rows"].items() if v.get("accepted")]
    print("accepted", res["accepted"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "money_flow.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
