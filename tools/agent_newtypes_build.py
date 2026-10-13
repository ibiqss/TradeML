"""Assemble the newtypes_20261013 snapshot: sampled Deribit option trades -> daily skew / put-call features; manifest with sha256.

Usage: python tools/agent_newtypes_build.py CHUNK_DIR
Daily features for day D use only sampled trades with timestamp < D 23:00 UTC (known at D+1 00:00).
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data/snapshots/newtypes_20261013"
HIST = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"


def parse(df):
    p = df["instrument_name"].str.split("-", expand=True)
    expiry = pd.to_datetime(p[1], format="%d%b%y", utc=True) + pd.Timedelta(hours=8)
    strike = p[2].str.replace("d", ".", regex=False).astype(float)
    t = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    T = (expiry - t).dt.total_seconds() / (365 * 86400)
    sig = df["iv"].astype(float) / 100
    S = df["index_price"].astype(float)
    with np.errstate(all="ignore"):
        d1 = (np.log(S / strike) + 0.5 * sig ** 2 * T) / (sig * np.sqrt(T))
    is_put = p[3] == "P"
    delta = np.where(is_put, norm.cdf(d1) - 1, norm.cdf(d1))
    return pd.DataFrame(dict(t=t, day=t.dt.floor("D"), put=is_put, dte=T * 365, delta=delta, iv=df["iv"].astype(float), amount=df["amount"].astype(float),
                             taker_buy=df["direction"].astype(str) == "buy"))


def daily(x):
    x = x[x["t"] < x["day"] + pd.Timedelta(hours=23)]
    rows = {}
    for day, g in x.groupby("day"):
        m = g[(g.dte >= 14) & (g.dte <= 60) & g.iv.between(1, 500)]
        puts = m[m.put & m.delta.between(-0.40, -0.10)]
        calls = m[~m.put & m.delta.between(0.10, 0.40)]
        skew = float(puts.iv.median() - calls.iv.median()) if len(puts) >= 5 and len(calls) >= 5 else np.nan
        pa, ca = g.loc[g.put, "amount"].sum(), g.loc[~g.put, "amount"].sum()
        pb = g.loc[g.put & g.taker_buy, "amount"].sum()
        rows[day] = dict(skew25_30d=skew, n_skew_puts=len(puts), n_skew_calls=len(calls), put_amount=pa, call_amount=ca,
                         put_taker_buy_amount=pb, n_trades=len(g), atm_iv_30d=float(m[m.delta.abs().between(0.4, 0.6)].iv.median()) if len(m) else np.nan)
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("day")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    chunks = Path(sys.argv[1])
    (SNAP / "deribit").mkdir(parents=True, exist_ok=True)
    files = {}
    for cur in ("BTC", "ETH"):
        raw = pd.concat([pd.read_parquet(p) for p in sorted(chunks.glob(f"{cur}_*.parquet"))], ignore_index=True)
        raw = raw.drop_duplicates("trade_id").sort_values("timestamp").reset_index(drop=True)
        raw["instrument_name"] = raw["instrument_name"].astype("category")
        tp = SNAP / f"deribit/{cur}_option_trades_sampled.parquet"
        raw.to_parquet(tp, compression="zstd", index=False)
        ts = pd.to_datetime(raw["timestamp"], unit="ms", utc=True)
        files[f"deribit/{cur}_option_trades_sampled.parquet"] = dict(
            source=HIST + f"?currency={cur}&kind=option&sorting=asc&count=1000",
            sampling="first page (<=1000 trades) starting at 00:00, 08:00, 16:00 UTC each day (end bound +8h)", rows=len(raw),
            first=str(ts.iloc[0]), last=str(ts.iloc[-1]), windows=int(raw["window_start"].nunique()),
            windows_truncated_share=round(float(raw.groupby("window_start")["page_has_more"].first().mean()), 3))
        d = daily(parse(raw))
        dp = SNAP / f"deribit/{cur}_options_daily.parquet"
        d.to_parquet(dp)
        files[f"deribit/{cur}_options_daily.parquet"] = dict(
            source=f"derived from deribit/{cur}_option_trades_sampled.parquet by tools/agent_newtypes_build.py", rows=len(d),
            first=str(d.index[0]), last=str(d.index[-1]), known_time="day D (trades < D 23:00 UTC) usable at D+1 00:00 UTC",
            skew_nan_days=int(d["skew25_30d"].isna().sum()))
        print(cur, len(raw), len(d), d["skew25_30d"].describe().round(2).to_dict())
    for a in ("btc", "eth"):
        p = SNAP / f"coinmetrics/coinmetrics_{a}_daily.parquet"
        d = pd.read_parquet(p)
        files[f"coinmetrics/coinmetrics_{a}_daily.parquet"] = dict(
            source="https://community-api.coinmetrics.io/v4/timeseries/asset-metrics (community, no key)", rows=len(d), first=str(d.index[0]),
            last=str(d.index[-1]), known_time="day D usable at D+2 00:00 UTC (EOD completion ~27h after D 00:00, max 33.5h observed)",
            vintage="current revision as of fetch; exchange labels retrospective (not point-in-time)")
    for k, v in files.items():
        p = SNAP / k
        v["sha256"], v["bytes"] = sha(p), p.stat().st_size
    man = dict(schema_version="newtypes_snapshot_v1", fetched_at=datetime.now(timezone.utc).isoformat(),
               note="SOL: no free flows/options series; studies map SOL -> BTC series", files=files)
    (SNAP / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
