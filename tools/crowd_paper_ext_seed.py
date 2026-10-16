"""Seed for tools/crowd_paper_ext.py from research data, plus research C/D/E daily nets for parity.

alts: per alt, Binance global account ratio thinned to the last point at or before each hour boundary (the only value crowd_paper.frame
reads), keyed by API time (create_time + 5 min), from START - 120 days; 1h closes keyed by open time from START - 240 days; funding.
daily: 00:00 days from START - 700 days to START - 1 day: BTC z24 and each alt's z24 (research frames). fee_obs: BTC fee observations
keyed by known time (D + 1 day). --research-out: research C (residual breadth), D (fees), E (mean x DVT) daily nets from START.
Usage: python tools/crowd_paper_ext_seed.py OUT.json [--start 2026-10-14] [--through YYYY-MM-DD] [--research-out R.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_alt_beta as ab  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_multicoin as cm  # noqa: E402
import crowd_newdata2 as nd  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
from crowd_sizing import pct  # noqa: E402

H = 3_600_000


def ms(ts):
    return int(pd.Timestamp(ts).timestamp() * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", default="2026-10-14")
    ap.add_argument("--research-out")
    ap.add_argument("--through", help="parity runs: include raw alt data and fee observations up to this day (simulates the live fetch)")
    a = ap.parse_args()
    t0 = pd.Timestamp(a.start, tz="UTC")
    t1 = pd.Timestamp(a.through, tz="UTC") if a.through else t0
    lab = sr.Lab()
    fee = nd.variables(lab)["OC_FEES"]["BTC"]  # research fee z, as-of daily (for the research nets)
    cm.XSNAP = cm.XSNAP_OLD = s20.XS
    days = lab.days
    alts, Z = {}, {}
    for s in s20.ALTS:
        f = cm.new_frame(s, lab.grid)
        Z[s] = f["global_ls_z"].rolling(24, min_periods=12).mean().reindex(days)
        m = pd.read_parquet(s20.XS / f"{s}USDT_metrics_5m.parquet", columns=["create_time", "count_long_short_ratio"]).dropna()
        tk = (pd.to_datetime(m["create_time"], utc=True) + pd.Timedelta(minutes=5)).astype("int64") // 10**6
        r = pd.Series(m["count_long_short_ratio"].astype(float).to_numpy(), index=tk.to_numpy()).sort_index()
        r = r[~r.index.duplicated(keep="last")]
        r = r[r.index >= ms(t0 - pd.Timedelta(days=120))]
        hour = -(-r.index.to_numpy() // H) * H  # ceil to the hour boundary this point serves
        keep = pd.Series(r.index.to_numpy(), index=hour).groupby(level=0).max().to_numpy()
        r = r.loc[keep]
        k = pd.read_parquet(s20.XS / f"{s}USDT_klines_1h.parquet", columns=["timestamp", "close"]).dropna()
        kt = pd.to_datetime(k["timestamp"], utc=True)
        k = k[(kt >= t0 - pd.Timedelta(days=240)) & (kt < t1)]
        fu = pd.read_parquet(s20.XS / f"{s}USDT_funding.parquet")
        tcol = "timestamp" if "timestamp" in fu.columns else "fundingTime"
        fcol = "funding_rate" if "funding_rate" in fu.columns else "fundingRate"
        ft = pd.to_datetime(fu[tcol], utc=True) if fu[tcol].dtype != "int64" else pd.to_datetime(fu[tcol], unit="ms", utc=True)
        fu = fu[(ft >= t0 - pd.Timedelta(days=30)) & (ft < t1)]
        ft = ft[fu.index]
        alts[s] = dict(ratio={str(int(t)): float(v) for t, v in r[r.index < ms(t1)].items()},
                       kline={str(ms(t)): float(c) for t, c in zip(pd.to_datetime(k["timestamp"], utc=True), k["close"].astype(float))},
                       funding={str(ms(t)): float(v) for t, v in zip(ft, fu[fcol].astype(float))})
    zb = lab.fr["BTC"]["global_ls_z"].rolling(24, min_periods=12).mean().reindex(days)
    pre = days[(days >= t0 - pd.Timedelta(days=700)) & (days < t0)]
    nan = lambda v: None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
    daily = dict(days=[ms(d) for d in pre], btc_z24=[nan(zb.get(d)) for d in pre], alt_z24={s: [nan(Z[s].get(d)) for d in pre] for s in s20.ALTS})
    o = pd.read_parquet(nd.SNAP / "onchain/btc_transaction_fees_usd_daily.parquet")
    known = pd.to_datetime(o["timestamp"], utc=True).dt.floor("D") + pd.Timedelta(days=1)
    fee_obs = {str(ms(k)): float(v) for k, v in zip(known, o["transaction_fees_usd"].astype(float)) if k <= t1}
    Path(a.out).write_text(json.dumps(dict(schema_version="crowd_paper_ext_seed_v1", start=str(t0), alts=alts, daily=daily, fee_obs=fee_obs),
                                      separators=(",", ":")), encoding="utf-8")
    print("seed", a.out, {s: len(v["ratio"]) for s, v in list(alts.items())[:3]}, "daily", len(pre), "fees", len(fee_obs))
    if a.research_out:
        zA = pd.DataFrame(Z)
        resid = {}
        for s in zA:
            y, x = zA[s], zb
            cov = (y * x).rolling(90, min_periods=60).mean() - y.rolling(90, min_periods=60).mean() * x.rolling(90, min_periods=60).mean()
            beta = (cov / x.rolling(90, min_periods=60).var()).shift(1)
            alpha = (y.rolling(90, min_periods=60).mean() - beta * x.rolling(90, min_periods=60).mean()).shift(1)
            rr = y - alpha - beta * x
            resid[s] = rr / rr.rolling(90, min_periods=60).std().shift(1)
        zR = pd.DataFrame(resid)
        lp, sp = pct((zR > .5).where(zR.notna()).mean(axis=1)), pct((zR < -.5).where(zR.notna()).mean(axis=1))
        md = sr.m2(pct(fee), sr.CENTER["thr"], sr.CENTER["mults"])
        A = lab.p3(1, 0, 0, 0)
        k = 1 / A.std()
        vol = A.rolling(60, min_periods=30).std().shift(1)
        dvt = ((1 / vol).clip(0.25 * k, 2 * k).fillna(k) / k).reindex(days).fillna(1.0)
        nets = {}
        for leg in "CDE":
            parts = []
            for s in ca.REF:
                mc = sr.m2(pd.Series(np.where(lab.w[s] < 0, lp, sp), index=days), sr.CENTER["thr"], sr.CENTER["mults"])
                mult = mc if leg == "C" else md if leg == "D" else (mc + md) / 2 * dvt
                n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * mult, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
                parts.append(s20.win(n, sr.START, sr.END))
            x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
            nets[leg] = {d.strftime("%Y-%m-%d"): float(v) for d, v in x.items() if d >= t0}
        nets["mult"] = {s: {d.strftime("%Y-%m-%d"): [float(sr.m2(pd.Series(np.where(lab.w[s] < 0, lp, sp), index=days), sr.CENTER["thr"], sr.CENTER["mults"])[d]),
                                                    float(md[d])] for d in days if d >= t0} for s in ca.REF}
        Path(a.research_out).write_text(json.dumps(nets), encoding="utf-8")
        print("research nets", {k: len(v) for k, v in nets.items()})


if __name__ == "__main__":
    main()
