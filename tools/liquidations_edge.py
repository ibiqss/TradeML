"""Real Binance liquidations (cryptohftdata, 2025-06-28 ..): LQ1 cascade reversal, LQ2 CROWD-F1 liquidation layer, LQ3 K2C4 bad days.

Plan: analysis/reports/liquidations_20261018/PLAN_liquidations.md (commit 9e29640a, written before the data and the results).
Usage: python tools/liquidations_edge.py OUT_DIR
"""
from __future__ import annotations

import glob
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
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402

LIQ = ROOT / "data/snapshots/cryptohftdata_20261018"
HIST = ROOT / "data/snapshots/refresh_20261014"
D0, SPLIT, END = (pd.Timestamp(x, tz="UTC") for x in ("2025-06-28", "2026-03-01", "2026-10-14"))
COST = 0.00055
H = pd.Timedelta(hours=1)


def read_object(path, columns):
    """cryptohftdata objects are plain parquet or a zstd-compressed parquet file (magic 28 B5 2F FD)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic == b"\x28\xb5\x2f\xfd":
        with pa.input_stream(str(path), compression="zstd") as s:
            return pq.read_table(pa.BufferReader(s.read()), columns=columns).to_pandas()
    return pd.read_parquet(path, columns=columns)


def hourly_liq(sym):
    man = json.loads((LIQ / "manifest.json").read_text(encoding="utf-8"))
    missing = {p.split("/")[1] + " " + p.split("/")[2] for p in man.get("missing", []) if p.endswith(f"/{sym}USDT_liquidations.parquet")}
    frames = [read_object(f, ["trade_time", "side", "filled_quantity", "average_price"])
              for f in glob.glob(str(LIQ / "binance_futures" / "*" / "*" / f"{sym}USDT_liquidations.parquet"))]
    x = pd.concat(frames, ignore_index=True)
    x["usd"] = x["filled_quantity"].astype(float) * x["average_price"].astype(float)
    x["h"] = pd.to_datetime(x["trade_time"], unit="ms", utc=True).dt.floor("h")
    g = x.groupby(["h", "side"])["usd"].sum().unstack(fill_value=0.0)
    grid = pd.date_range(D0, END, freq="h", tz="UTC")
    out = pd.DataFrame(dict(LL=g.get("SELL", pd.Series(dtype=float)), LS=g.get("BUY", pd.Series(dtype=float)))).reindex(grid).fillna(0.0)
    miss = pd.DatetimeIndex([pd.Timestamp(f"{m.split()[0]} {m.split()[1]}:00", tz="UTC") for m in missing])
    out.loc[out.index.isin(miss)] = np.nan
    return out


def zlog(x):
    v = np.log1p(x)
    m = v.shift(1).rolling(720, min_periods=240).mean()
    s = v.shift(1).rolling(720, min_periods=240).std()
    return (v - m) / s


def bars(sym):
    k = pd.read_parquet(HIST / f"historical/{sym}USDT_1h.parquet", columns=["timestamp", "open", "close"])
    k.index = pd.to_datetime(k["timestamp"], utc=True)
    k = k[~k.index.duplicated()].sort_index()[["open", "close"]].astype(float)
    f = pd.read_parquet(HIST / f"futures_context/{sym}USDT_funding.parquet", columns=["timestamp", "funding_rate"])
    ft = pd.to_datetime(f["timestamp"], utc=True).dt.floor("h")
    fund = pd.Series(f["funding_rate"].astype(float).to_numpy(), index=ft).groupby(level=0).sum()
    return k, fund.reindex(k.index).fillna(0.0)  # settlement at the start of bar T is paid by positions held into T


def tclust(r, t):
    d = pd.Series(r).groupby(pd.DatetimeIndex(t).floor("D")).mean()
    return float(d.mean() / d.std() * math.sqrt(len(d))) if len(d) > 2 and d.std() > 0 else float("nan")


def lq1(L, rng, mode="z"):
    """mode 'z': log1p USD z >= 3 (LQ1); 'pct': USD > 99th percentile of the previous 720 hours (LQ1b, plan amendment)."""
    res = {}
    for Hh in (24, 4):
        trades, pools = [], {}
        for s in ca.REF:
            k, fund = bars(s)
            lq = L[s].reindex(k.index)
            r = k["close"] / k["open"] - 1
            sig = r.shift(1).rolling(720, min_periods=240).std()
            if mode == "z":
                hl, hs = zlog(lq["LL"]) >= 3, zlog(lq["LS"]) >= 3
            else:
                hl = lq["LL"] > lq["LL"].shift(1).rolling(720, min_periods=240).quantile(0.99)
                hs = lq["LS"] > lq["LS"].shift(1).rolling(720, min_periods=240).quantile(0.99)
            side = pd.Series(np.where(hl & (r <= -1.5 * sig), 1.0, np.where(hs & (r >= 1.5 * sig), -1.0, 0.0)), index=k.index)
            o = k["open"].to_numpy()
            fc = np.concatenate([[0.0], np.cumsum(fund.to_numpy())])
            idx = k.index

            def net(i, sd, o=o, fc=fc):
                e, x = i + 1, i + 1 + Hh  # enter at the next bar's open, exit Hh bars later at the open
                if x >= len(o) or not (np.isfinite(o[e]) and np.isfinite(o[x])):
                    return np.nan
                return sd * (o[x] / o[e] - 1) - 2 * COST - sd * (fc[x] - fc[e])  # funding settled at bars e+1 .. x-1? approx: bars e .. x-1
            pools[s] = (np.flatnonzero((idx >= D0) & (idx <= END)), idx, net)
            busy = -1
            for i in np.flatnonzero(side.to_numpy() != 0):
                if idx[i] < D0 or idx[i] > END - pd.Timedelta(hours=Hh + 2) or i < busy:
                    continue
                v = net(i, side.iloc[i])
                if np.isfinite(v):
                    trades.append(dict(coin=s, t=idx[i], side=side.iloc[i], net=v))
                    busy = i + 1 + Hh
        T = pd.DataFrame(trades)
        out = {}
        for per, a, b in (("KURMA", D0, SPLIT), ("TEST", SPLIT, END), ("BOTH", D0, END)):
            x = T[(T.t >= a) & (T.t < b)] if len(T) else T
            if len(x) == 0:
                out[per] = dict(n=0)
                continue
            null = []
            for _ in range(300):
                vals = []
                for row in x.itertuples():
                    cand, idx, nf = pools[row.coin]
                    mon = idx[cand].to_period("M")
                    c = cand[mon == pd.Period(row.t, "M")]
                    v = nf(int(rng.choice(c)), row.side)
                    if np.isfinite(v):
                        vals.append(v)
                null.append(np.mean(vals))
            out[per] = dict(n=len(x), long=int((x.side > 0).sum()), short=int((x.side < 0).sum()), bps=round(float(x.net.mean() * 1e4), 1),
                            t=round(tclust(x.net.to_numpy(), x.t), 2), null_bps=round(float(np.mean(null) * 1e4), 1),
                            p=round(float(np.mean(np.array(null) >= x.net.mean())), 3), win=round(float((x.net > 0).mean()), 2))
        k_, t_ = out["KURMA"], out["TEST"]
        out["accepted"] = bool(Hh == 24 and all(o_.get("n", 0) >= 20 and o_.get("bps", -1) > 0 and o_.get("bps", -1) > o_.get("null_bps", 9e9) for o_ in (k_, t_))
                               and out["BOTH"].get("t", 0) >= 2)
        res[f"H{Hh}"] = out
    return res


def lq2(L, lab):
    days = lab.days
    sh = lambda x: float(x.mean() / x.std() * math.sqrt(365)) if x.std() > 0 else float("nan")
    books = {}
    for name in ("F1", "F1_LIQ"):
        parts = []
        for s in ca.REF:
            f = lab.fr[s]
            z = f["z24"].reindex(days).abs()
            w = lab.w[s].fillna(0.0).where(z >= 0.75, 0.0)
            if name == "F1_LIQ":
                lq = L[s]
                ll = lq["LL"].rolling(24, min_periods=20).sum().shift(1)  # hours d-24 .. d-1 (bar opened d-1 closes at d)
                ls = lq["LS"].rolling(24, min_periods=20).sum().shift(1)
                ll, ls = ll.reindex(days), ls.reindex(days)
                crowd_long = w < 0  # we are short -> the crowd is long
                share = pd.Series(np.where(crowd_long, ll / (ll + ls), ls / (ll + ls)), index=days)
                m = pd.Series(np.where(share >= 0.65, 1.5, np.where(share <= 0.35, 0.5, 1.0)), index=days).where(share.notna(), 1.0)
                w = w * m
            n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(n)
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        books[name] = x[(x.index >= D0 + pd.Timedelta(days=10)) & (x.index < END)]
    base = books["F1"]
    k0 = base[base.index < SPLIT].std()
    out = {}
    for name, x in books.items():
        x = x * (k0 / x[x.index < SPLIT].std())
        out[name] = dict(KURMA=round(sh(x[x.index < SPLIT]), 2), TEST=round(sh(x[x.index >= SPLIT]), 2),
                         KURMA_pct=round(float(x[x.index < SPLIT].sum() * 100), 1), TEST_pct=round(float(x[x.index >= SPLIT].sum() * 100), 1))
    out["accepted"] = bool(out["F1_LIQ"]["KURMA"] >= out["F1"]["KURMA"] + 0.05 and out["F1_LIQ"]["TEST"] >= out["F1"]["TEST"] + 0.05)
    return out


def lq3(L):
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr = [t for t in core.execute(items, {"K2": 168, "C4": 72}, start=D0)[0] if t["status"] != "PENDING"]
    if not tr:
        return dict(n_trades=0)
    K = kr.daily_mtm(tr, data)
    K = K[(K.index >= D0) & (K.index < END)]
    rows = []
    for d, v in K.items():
        open_ = [t for t in tr if t["entry_time"].floor("D") <= d <= data[t["symbol"]]["_index"][t["exit_j"]].floor("D")]
        if not open_:
            continue
        zs = []
        for t in open_:
            col = "LS" if t["side"] < 0 else "LL"  # liquidations that hurt us: shorts squeezed when we are short
            z = zlog(L[t["symbol"]][col])
            zs.append(float(z[(z.index >= d - pd.Timedelta(days=1)) & (z.index < d + pd.Timedelta(days=1))].max()))
        rows.append(dict(day=d, pnl=float(v), own_side_liq_z_max=float(np.nanmax(zs)) if zs else np.nan))
    R = pd.DataFrame(rows)
    if R.empty:
        return dict(n_days=0)
    cut = R.pnl.quantile(0.05)
    bad, rest = R[R.pnl <= cut], R[R.pnl > cut]
    return dict(n_trades=len(tr), n_position_days=len(R), worst5pct_days=len(bad),
                worst_days_median_z=round(float(bad.own_side_liq_z_max.median()), 2), other_days_median_z=round(float(rest.own_side_liq_z_max.median()), 2),
                worst_days_share_z_ge3=round(float((bad.own_side_liq_z_max >= 3).mean()), 2), other_days_share_z_ge3=round(float((rest.own_side_liq_z_max >= 3).mean()), 2),
                worst=[dict(day=str(r.day.date()), pnl_pct=round(r.pnl * 100, 2), z=round(r.own_side_liq_z_max, 2)) for r in bad.nsmallest(8, "pnl").itertuples()])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    L = {s: hourly_liq(s) for s in ca.REF}
    cov = {s: dict(hours=int(L[s].LL.notna().sum()), missing_hours=int(L[s].LL.isna().sum()), ll_musd=round(float(L[s].LL.sum() / 1e6), 1),
                   ls_musd=round(float(L[s].LS.sum() / 1e6), 1)) for s in ca.REF}
    print("coverage", cov, flush=True)
    rng = np.random.default_rng(20261018)
    res = dict(schema_version="liquidations_edge_v1", plan="analysis/reports/liquidations_20261018/PLAN_liquidations.md", coverage=cov, LQ1=lq1(L, rng))
    print("LQ1", json.dumps(res["LQ1"], default=str), flush=True)
    res["LQ1b"] = lq1(L, np.random.default_rng(20261019), mode="pct")
    print("LQ1b", json.dumps(res["LQ1b"], default=str), flush=True)
    lab = sr.Lab()
    res["LQ2"] = lq2(L, lab)
    print("LQ2", res["LQ2"], flush=True)
    res["LQ3"] = lq3(L)
    print("LQ3", json.dumps(res["LQ3"], default=str), flush=True)
    (out / "liquidations_edge.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
