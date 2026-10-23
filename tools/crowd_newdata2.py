"""Do the newdata2 sources (CFTC TFF, Hyperliquid funding, BTC on-chain, COIN-M OI/taker) improve CROWD_MA200 sizing?

Plan: analysis/reports/crowd_risk_20261015/PLAN_newdata2_sizing.md (written before results).
Usage: python tools/crowd_newdata2.py OUT_DIR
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
import crowd_economics as ce  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
from crowd_sizing import pct  # noqa: E402

SNAP = ROOT / "data/snapshots/newdata2_20261016"
SEL1 = pd.Timestamp("2025-11-01", tz="UTC")
DAY = pd.Timedelta(days=1)
CFTC_MAP = dict(BTC="BITCOIN - CHICAGO MERCANTILE EXCHANGE", ETH="ETHER CASH SETTLED - CHICAGO MERCANTILE EXCHANGE",
                SOL="BITCOIN - CHICAGO MERCANTILE EXCHANGE")
DIRECTIONAL = ("CFTC_LEV", "CFTC_AM", "HL_FUND", "HL_SPREAD", "CM_OI", "CM_TAKER")


def sh(x):
    return round(float(x.mean() / x.std() * math.sqrt(365)), 2)


def stats(x):
    return dict(all=sh(x), sel=sh(x[x.index < SEL1]), m11=sh(x[x.index >= SEL1]))


def dz(x, win=90, minp=60):
    return (x - x.rolling(win, min_periods=minp).mean()) / x.rolling(win, min_periods=minp).std()


def asof(series, days):
    s = series.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(days)).ffill().reindex(days)


def variables(lab):
    days, grid = lab.days, lab.grid
    out = {}
    c = pd.read_parquet(SNAP / "cftc/tff_crypto_weekly.parquet")
    for col in [x for x in c.columns if x.startswith("pct_of_oi_")]:
        c[col] = pd.to_numeric(c[col], errors="coerce")
    c["known_at"] = pd.to_datetime(c["known_at"], utc=True)
    for name, who in (("CFTC_LEV", "lev_money"), ("CFTC_AM", "asset_mgr")):
        out[name] = {}
        for s, mkt in CFTC_MAP.items():
            x = c[c["market_and_exchange_names"] == mkt].set_index("known_at")
            out[name][s] = asof(x[f"pct_of_oi_{who}_long"] - x[f"pct_of_oi_{who}_short"], days)
    out["HL_FUND"], out["HL_SPREAD"] = {}, {}
    for s in ca.REF:
        h = pd.read_parquet(SNAP / f"hyperliquid/{s}_funding_1h.parquet")
        h.index = pd.to_datetime(h["timestamp"], utc=True).dt.ceil("h")
        hf = h["fundingRate"].astype(float).groupby(level=0).sum().reindex(grid)
        h24 = hf.rolling(24, min_periods=20).sum()
        b24 = lab.fr[s]["fund_hourly"].rolling(24).sum()
        out["HL_FUND"][s] = cc.z(h24).reindex(days)
        out["HL_SPREAD"][s] = cc.z(h24 - b24).reindex(days)
    for name, chart in (("OC_FEES", "transaction_fees_usd"), ("OC_TX", "n_transactions"), ("OC_ADDR", "n_unique_addresses")):
        o = pd.read_parquet(SNAP / f"onchain/btc_{chart}_daily.parquet")
        v = pd.Series(o[chart].astype(float).to_numpy(), index=pd.to_datetime(o["timestamp"], utc=True).dt.floor("D") + DAY)  # D usable D+1
        zz = asof(dz(v), days)
        out[name] = {s: zz for s in ca.REF}
    out["CM_OI"], out["CM_TAKER"] = {}, {}
    for s in ca.REF:
        m = pd.read_parquet(SNAP / f"binance_cm/{s}USD_PERP_metrics_5m.parquet")
        m.index = pd.to_datetime(m["create_time"], utc=True) + pd.Timedelta(minutes=5)
        m = m[~m.index.duplicated(keep="last")].sort_index()
        oi = cc.known(m["sum_open_interest_value"].astype(float).dropna(), grid)
        tk = cc.known(m["sum_taker_long_short_vol_ratio"].astype(float).dropna(), grid)
        out["CM_OI"][s] = cc.z(np.log(oi / oi.shift(72))).reindex(days)
        out["CM_TAKER"][s] = cc.z(tk.rolling(24, min_periods=12).mean()).reindex(days)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    V = variables(lab)
    base = lab.p3(1, 0, 0, 0)
    M = stats(base)
    res = dict(schema_version="crowd_newdata2_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=M, variants={})
    print("M", M, flush=True)

    def book(mults):
        parts = []
        for s in ca.REF:
            cost = "maker" if s in lab.wins else "taker"
            n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * mults[s], pd.Series(1 / 3, index=lab.days), cost, lab.wins.get(s))
            parts.append(n[(n.index >= sr.START) & (n.index < sr.END)])
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    series = {"M": base}  # daily books for re-evaluation (2026-10-23 rejection ledger)
    for name, per in V.items():
        forms = {"raw": per}
        if name in DIRECTIONAL:
            forms["aligned"] = {s: per[s] * np.sign(lab.w[s]).replace(0, np.nan) for s in ca.REF}
        for form, x in forms.items():
            p = {s: pct(x[s]) for s in ca.REF}
            cand, books = {}, {}
            for d in (1, -1):
                mults = {s: sr.m2(p[s] if d > 0 else 1 - p[s], sr.CENTER["thr"], sr.CENTER["mults"]) for s in ca.REF}
                books[d] = book(mults)
                cand[d] = stats(books[d])
            d = max(cand, key=lambda k: cand[k]["sel"])
            r = cand[d]
            cover = float(np.mean([x[s][(x[s].index >= sr.START)].notna().mean() for s in ca.REF]))
            ok = bool(r["sel"] >= M["sel"] + 0.05 and r["m11"] >= M["m11"] + 0.05)
            key = f"{name}|{form}"
            series[key] = books[d]
            res["variants"][key] = dict(direction="high->bigger" if d > 0 else "high->smaller", coverage=round(cover, 2), accepted=ok, **r,
                                        other_direction=cand[-d])
            print(f"{key:20s} dir {d:+d} cov {cover:.2f} | sh all {r['all']} sel {r['sel']} 11m {r['m11']} | accepted {ok}", flush=True)
    res["accepted"] = [k for k, v in res["variants"].items() if v["accepted"]]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(series).to_parquet(out / "crowd_newdata2_series.parquet")
    (out / "crowd_newdata2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("accepted", res["accepted"])


if __name__ == "__main__":
    main()
