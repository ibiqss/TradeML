"""Snapshot-only data access. No network, credentials, filenames supplied by proposals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from .signals import asof_series, check_grid, HOUR


def table(path):
    value=pd.read_parquet(path)
    key="timestamp" if "timestamp" in value else "create_time"
    value.index=pd.to_datetime(value.pop(key),utc=True)
    if not value.index.is_unique or not value.index.is_monotonic_increasing:
        raise ValueError(f"NON_COMPARABLE: duplicate/unordered source {path.name}")
    return value


def load(campaign,root):
    policy=campaign["policy"];start=pd.Timestamp(policy["start"]);end=pd.Timestamp(policy["end"])
    raw={};funding={};coverage={}
    for symbol in policy["symbols"]:
        sources={r["kind"]:gov.reference(root,r) for r in campaign["inputs"] if r["symbol"]==symbol}
        candles=table(sources["ohlcv"])
        # Fixed warm-up horizon. No future data beyond the locked scope end.
        candles=candles.loc[start-pd.Timedelta(days=30):end].copy()
        check_grid(candles)
        if candles.index[0]>start-pd.Timedelta(days=20) or candles.index[-1]!=end:
            raise ValueError("NON_COMPARABLE: incomplete warmup/research scope")
        flow=table(sources["flow"])
        quote=flow["agg_trade_quote_volume"].replace(0,np.nan)
        candles["flow_delta_raw"]=(flow["agg_large_delta_quote_10k"]/quote).reindex(candles.index)
        oi=table(sources["oi"])
        column="sum_open_interest" if "sum_open_interest" in oi else "open_interest"
        available=candles.index+HOUR-pd.Timedelta(nanoseconds=1)
        candles["open_interest"]=asof_series(oi,available,column=column,max_age=pd.Timedelta(minutes=10)).to_numpy()
        rates=table(sources["funding"])
        rates=rates[["funding_rate","mark_price"]]
        if not np.isfinite(rates.funding_rate.to_numpy(dtype=float)).all():raise ValueError("invalid funding rates")
        candles["funding_rate_raw"]=asof_series(rates,available,column="funding_rate",max_age=pd.Timedelta(hours=8)).to_numpy()
        raw[symbol]=candles
        funding[symbol]=rates
        relevant=candles.loc[start:end]
        coverage[symbol]=dict(ohlcv_rows=len(relevant),flow_fraction=float(relevant.flow_delta_raw.notna().mean()),
                              oi_fraction=float(relevant.open_interest.notna().mean()),funding_fraction=float(relevant.funding_rate_raw.notna().mean()),
                              oi_availability="last timestamp <= candle close; max age 10 minutes",
                              flow_availability="hourly aggregate known at candle close; publication delay not measured")
    return raw,funding,coverage


def funding_for_trade(row,rates,raw):
    a=pd.Timestamp(row["entry_time"]);b=pd.Timestamp(row["outcome_available_at"])
    # At a candle-close exit, the settlement exactly at next hour belongs
    # after that exit. A position opened at settlement does not earn/pay it.
    events=rates.loc[(rates.index>a)&(rates.index<b)]
    # Binance settlement timestamps contain small millisecond jitter around the
    # nominal 8-hour schedule.  Permit only that bounded source-clock jitter;
    # real missing settlements still fail closed.
    tolerance=pd.Timedelta(minutes=1)
    covering=rates.loc[(rates.index>=a-pd.Timedelta(hours=8)-tolerance)&(rates.index<=b+pd.Timedelta(hours=8)+tolerance)]
    if covering.empty or covering.index[0]>a+tolerance or covering.index[-1]<b-tolerance or (covering.index.to_series().diff().dropna()>pd.Timedelta(hours=8)+tolerance).any():
        raise ValueError("NON_COMPARABLE: funding settlement coverage gap")
    marks=events["mark_price"]
    if not np.isfinite(marks.to_numpy(dtype=float)).all() or (marks<=0).any():
        raise ValueError("NON_COMPARABLE: funding settlement mark missing/invalid")
    direction=1 if row["side"]=="LONG" else -1
    return float((-direction*events.funding_rate*marks/row["entry_price"]*10000).sum())
