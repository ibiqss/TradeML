"""Comprehensive conditional map of CROWD decisions incl. altcoins and cross-coin breadth contexts.

Plan: analysis/strategy_factory/ideas/crowd_context_20261015/PLAN.md, addendum (commit 9a1726a1), written before these results.
U1 = BTC/ETH/SOL own signal, U2 = 13 alts own signal, U3 = 13 alts BTC signal. Descriptive, previously inspected history.
Usage: python tools/crowd_context_all.py OUT_DIR
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import crowd_variants as cv  # noqa: E402  (refresh_20261014 paths, cc.END)
import crowd_multicoin as cm  # noqa: E402
import combo_context_study as cc  # noqa: E402
from crowd_context import boot  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

REF = ("BTC", "ETH", "SOL")
ALTS = ("AVAX", "LTC", "DOT", "NEAR", "BCH", "TRX", "ATOM", "ETC", "XRP", "BNB", "DOGE", "ADA", "LINK")
SEL0, END, HALF = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2026-10-14", tz="UTC"), pd.Timestamp("2024-07-01", tz="UTC")
REFSNAP = ROOT / "data/snapshots/refresh_20261014"
HOUR = pd.Timedelta(hours=1)
SIGNED = ("funding_z", "toptrader_z", "taker_buy_24h", "ret_72h", "tsmom")
UNSIGNED = ("oi_72h_z", "volume_z", "rv7_rv90", "abs_z24")
BREADTH = ("breadth_crowd", "others_z", "breadth_oi", "breadth_funding")
SEED = 20261015


def ctx_frame(s, grid):
    if s in REF:
        kp, mp, fp = REFSNAP / f"historical/{s}USDT_1h.parquet", REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", REFSNAP / f"futures_context/{s}USDT_funding.parquet"
    else:
        snap = cm.snap_of(s)
        kp, mp, fp = snap / f"{s}USDT_klines_1h.parquet", snap / f"{s}USDT_metrics_5m.parquet", snap / f"{s}USDT_funding.parquet"
    k = pd.read_parquet(kp, columns=["timestamp", "close", "volume", "quote_volume", "taker_buy_volume"])
    k.index = cc._utc(k["timestamp"]) + HOUR
    k = k[~k.index.duplicated(keep="last")].sort_index().reindex(grid)
    m = pd.read_parquet(mp, columns=["create_time", "sum_open_interest_value", "sum_toptrader_long_short_ratio", "count_long_short_ratio"])
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    m = m.sort_index()
    oi = cc.known(m["sum_open_interest_value"].astype(float).dropna(), grid)
    top = cc.known(m["sum_toptrader_long_short_ratio"].astype(float).dropna(), grid)
    glob = cc.known(m["count_long_short_ratio"].astype(float).dropna(), grid)
    fund = cc.funding_hourly(fp, grid)  # known time (features)
    c = k["close"].astype(float)
    lr = np.log(c).diff()
    f = pd.DataFrame(index=grid)
    f["close"], f["fund_hourly"], f["global_ls_z"] = c, cc.funding_hourly(fp, grid, accrual=True), cc.z(glob)
    f["z24"] = f["global_ls_z"].rolling(24, min_periods=12).mean()
    f["oi_72h_z"] = cc.z(np.log(oi / oi.shift(72)))
    f["funding_z"] = cc.z(fund.rolling(24).sum())
    f["toptrader_z"] = cc.z(top)
    f["taker_buy_24h"] = k["taker_buy_volume"].astype(float).rolling(24).sum() / k["volume"].astype(float).rolling(24).sum() - 0.5
    f["volume_z"] = cc.z(k["quote_volume"].astype(float).rolling(24).sum())
    f["rv7_rv90"] = lr.rolling(168, min_periods=84).std() / lr.rolling(2160, min_periods=720).std()
    f["ret_72h"] = np.log(c / c.shift(72))
    f["tsmom"] = sum(np.sign(c / c.shift(L * 24) - 1) for L in (7, 14, 28, 56)) / 4
    return f


def unit_decisions(frames, coins, w_fn, panel):
    rows = []
    for s in coins:
        f = frames[s]
        w = pd.Series(w_fn(s, f), index=f.index)
        pos = w.where(f.index.hour == 0).ffill().fillna(0.0)
        held = pos.shift(1).fillna(0.0)
        hr = held * f["close"].pct_change(fill_method=None).fillna(0.0) - held.diff().abs().fillna(0.0) * cv.COST - held * f["fund_hourly"]
        fwd = hr[::-1].rolling(24, min_periods=24).sum()[::-1].shift(-1)
        at = f.index[f.index.hour == 0]
        d = pd.DataFrame(index=at)
        d["symbol"], d["w"], d["net"] = s, w.reindex(at).to_numpy(), fwd.reindex(at).to_numpy()
        cd = -np.sign(d["w"])
        ctx = f.reindex(at)
        for c in SIGNED:
            d[c] = ctx[c] * cd
        for c in UNSIGNED[:-1]:
            d[c] = ctx[c]
        d["abs_z24"] = ctx["z24"].abs()
        others = [o for o in panel["z24"].columns if o != s]
        zo = panel["z24"][others].reindex(at)
        d["breadth_crowd"] = (zo.mul(cd, axis=0) > 0.5).where(zo.notna()).mean(axis=1)
        d["others_z"] = zo.mean(axis=1) * cd
        d["breadth_oi"] = panel["oi_72h_z"][others].reindex(at).mean(axis=1)
        d["breadth_funding"] = panel["funding_z"][others].reindex(at).mean(axis=1) * cd
        rows.append(d[(d["w"] != 0) & (d.index >= SEL0) & (d.index < END)])
    return pd.concat(rows).sort_index()


def ctx_map(d, coin_share, rng):
    res, pvals = {}, {}
    for c in SIGNED + UNSIGNED + BREADTH:
        x = d[[c, "net", "symbol"]].dropna()
        q1, q2 = x[c].quantile(1 / 3), x[c].quantile(2 / 3)
        lo, hi = x[c] <= q1, x[c] >= q2
        if lo.sum() < 30 or hi.sum() < 30:
            continue
        ci, dist = boot(x["net"], hi, lo, rng)
        diff = x.loc[hi, "net"].mean() - x.loc[lo, "net"].mean()
        se = dist.std(ddof=1)
        pvals[c] = float(2 * (1 - statistics.NormalDist().cdf(abs(diff / se)))) if se > 0 else 1.0
        halves = {hk: round(float((x.loc[hi & m, "net"].mean() - x.loc[lo & m, "net"].mean()) * 1e4), 1)
                  for hk, m in (("half1", x.index < HALF), ("half2", x.index >= HALF))}
        coins = {s: round(float((g.loc[g[c] >= q2, "net"].mean() - g.loc[g[c] <= q1, "net"].mean()) * 1e4), 1) for s, g in x.groupby("symbol")}
        res[c] = dict(n=int(len(x)), low_bps=round(float(x.loc[lo, "net"].mean() * 1e4), 1), mid_bps=round(float(x.loc[~(lo | hi), "net"].mean() * 1e4), 1),
                      high_bps=round(float(x.loc[hi, "net"].mean() * 1e4), 1), hi_minus_lo_bps=round(float(diff * 1e4), 1),
                      ci90_bps=[round(float(v * 1e4), 1) for v in ci], **halves, by_coin=coins)
    q = adjusted_pvalues(pvals, method="BH")
    for c, v in res.items():
        v["q_bh"] = round(float(q[c]), 4)
        sgn = np.sign(v["hi_minus_lo_bps"])
        share = np.mean([np.sign(b) == sgn for b in v["by_coin"].values() if np.isfinite(b)])
        v["coin_share_same_sign"] = round(float(share), 2)
        v["useful"] = bool((v["ci90_bps"][0] > 0 or v["ci90_bps"][1] < 0) and np.sign(v["half1"]) == np.sign(v["half2"]) == sgn
                           and share >= coin_share and v["q_bh"] <= 0.10)
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    grid = pd.date_range(cc.START + HOUR, cc.END, freq="h", tz="UTC")
    frames = {s: ctx_frame(s, grid) for s in REF + ALTS}
    panel = {c: pd.DataFrame({s: f[c] for s, f in frames.items()}) for c in ("z24", "oi_72h_z", "funding_z")}
    base = cv.variants()["BASE"]
    btc_w = pd.Series(base(frames["BTC"]), index=grid)
    units = dict(U1_ref_own=(REF, lambda s, f: base(f), 2 / 3), U2_alts_own=(ALTS, lambda s, f: base(f), 0.6),
                 U3_alts_btc=(ALTS, lambda s, f: btc_w.reindex(f.index).to_numpy(), 0.6))
    res = dict(schema_version="crowd_context_all_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", units={})
    for name, (coins, fn, share) in units.items():
        d = unit_decisions(frames, coins, fn, panel)
        m = ctx_map(d, share, rng)
        res["units"][name] = dict(decisions=int(len(d)), mean_net_bps=round(float(d["net"].mean() * 1e4), 1), contexts=m,
                                  useful=[c for c, v in m.items() if v["useful"]])
        print(f"== {name}: decisions {len(d)} mean net {d['net'].mean() * 1e4:.1f} bps")
        for c, v in m.items():
            print(f"  {c:16s} low {v['low_bps']:7.1f} mid {v['mid_bps']:7.1f} high {v['high_bps']:7.1f} | hi-lo {v['hi_minus_lo_bps']:7.1f} ci {v['ci90_bps']} "
                  f"h {v['half1']}/{v['half2']} coins_same {v['coin_share_same_sign']} q {v['q_bh']} {'USEFUL' if v['useful'] else ''}", flush=True)
        print("  useful", res["units"][name]["useful"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_context_all.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
