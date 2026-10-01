"""Closed-hour feature equations for the exact frozen reference adapters.

Inputs are aligned source bars, not a completed trade ledger. Source collectors
must supply availability timestamps; missing feeds cannot be replaced by model
medians. This module contains no fitting, research search or filesystem I/O.
"""
import numpy as np
import pandas as pd
from analysis.strategy_factory.regime_contract import build_regime_table
from .reference_sources import SOURCE_COMPLETION_WINDOW_SECONDS,validate_bar_identity

SYMBOLS=("BTC","ETH","SOL")
MICRO=("agg_trade_quote_volume","agg_large_delta_quote_10k","agg_large_delta_quote_50k","agg_large_sell_quote_50k")


def divide(a,b):
    return (a/b.replace(0.,np.nan)).replace([np.inf,-np.inf],np.nan)


def build_closed_features(sources, *, decision_at, schema_hashes, ready_at=None):
    if set(sources)!=set(SYMBOLS):
        raise ValueError("three synchronous symbol sources required")
    decision=pd.Timestamp(decision_at)
    if decision.tzinfo is None:
        raise ValueError("decision requires UTC timezone")
    frames={}
    expected=None
    for symbol in SYMBOLS:
        source=sources[symbol]
        if not isinstance(source.index,pd.DatetimeIndex) or source.index.tz is None:
            raise ValueError("source requires UTC timestamps")
        if not source.index.is_unique or not source.index.is_monotonic_increasing:
            raise ValueError("duplicate or unordered source")
        value=source.loc[source.index+pd.Timedelta(hours=1)<=decision].copy()
        validate_bar_identity(value,"source")
        value.attrs={}
        if len(value)<241 or value.index[-1]+pd.Timedelta(hours=1)!=decision:
            raise RuntimeError("INCOMPLETE_RECOVERY: feature warmup/freshness")
        if not (value.index.to_series().diff().dropna()==pd.Timedelta(hours=1)).all():
            raise RuntimeError("INCOMPLETE_RECOVERY: source candle gap")
        if expected is not None and not value.index.equals(expected):
            raise RuntimeError("INCOMPLETE_RECOVERY: peer timestamp mismatch")
        expected=value.index
        required=("open","high","low","close","volume","delta_ratio","open_interest","funding_rate",*MICRO)
        if any(name not in value for name in required):
            raise RuntimeError("INCOMPLETE_RECOVERY: required source column missing")
        for name in required:
            value[name]=pd.to_numeric(value[name],errors="coerce")
            if not np.isfinite(value[name].to_numpy(dtype=float)).all():
                raise RuntimeError("INCOMPLETE_RECOVERY: source cell missing: "+name)
        close_time=value.index+pd.Timedelta(hours=1)
        readiness=(pd.to_datetime(value["decision_available_at"],utc=True,errors="coerce")
                   if "decision_available_at" in value else pd.Series(close_time,index=value.index))
        if ready_at is not None:
            ready=pd.Timestamp(ready_at)
            if ready.tzinfo is None:
                raise ValueError("readiness timezone required")
            if (readiness>ready).any():
                raise RuntimeError("INCOMPLETE_RECOVERY: future decision readiness")
        elif (readiness>decision).any():
            raise RuntimeError("INCOMPLETE_RECOVERY: future decision readiness")
        if readiness.isna().any() or ((readiness-close_time)<pd.Timedelta(0)).any() or ((readiness-close_time)>pd.Timedelta(seconds=SOURCE_COMPLETION_WINDOW_SECONDS)).any():
            raise RuntimeError("WAITING_DATA: decision completion window exceeded")
        for name,ttl in (("ohlcv_available_at",pd.Timedelta(hours=1)),("flow_available_at",pd.Timedelta(hours=1)),
                         ("oi_available_at",pd.Timedelta(hours=1)),("funding_available_at",pd.Timedelta(hours=8))):
            # The runtime deliberately transitions from the immutable
            # retrospective bootstrap (``frozen_archive_end_v2``) to live
            # receipt-bounded rows (``live_asof_v1``).  Requiring one policy
            # for the whole 512-row continuation incorrectly rejects the
            # first live hour and turns a valid cycle into recovery-only.
            # Validate policy values, then apply the funding TTL per row:
            # frozen funding is selected at hourly OPEN and may therefore be
            # nine hours old at the close; live/close funding keeps the
            # ordinary eight-hour receipt bound.
            ttl_by_row=None
            if "source_context_policy" in value:
                allowed={"close_asof_v1","live_asof_v1","frozen_bucket_v1","frozen_archive_end_v2"}
                policies=value["source_context_policy"].astype("string")
                if not policies.isin(allowed).all():
                    raise RuntimeError("unknown source context time policy")
                if name=="funding_available_at":
                    ttl_by_row=pd.Series(pd.Timedelta(hours=8),index=value.index)
                    ttl_by_row.loc[policies.isin({"frozen_bucket_v1","frozen_archive_end_v2"})]=pd.Timedelta(hours=9)
            if name not in value:
                raise RuntimeError("source availability evidence missing: "+name)
            available=pd.to_datetime(value[name],utc=True,errors="coerce")
            age=pd.Series(close_time,index=value.index)-available
            too_old=(age>ttl_by_row) if ttl_by_row is not None else (age>ttl)
            preclose=(available<close_time) if name in {"ohlcv_available_at","flow_available_at"} else False
            if (available.isna().any() or (available>readiness).any()
                    or (preclose.any() if hasattr(preclose,"any") else preclose) or too_old.any()):
                raise RuntimeError("INCOMPLETE_RECOVERY: future/stale source: "+name)
        if (value[["open","high","low","close","open_interest"]]<=0).any().any():
            raise ValueError("invalid price/OI")
        if ((value.high < value[["open","close","low"]].max(axis=1)) |
            (value.low > value[["open","close","high"]].min(axis=1))).any():
            raise ValueError("invalid OHLC")
        previous=value.close.shift(1)
        tr=pd.concat([value.high-value.low,(value.high-previous).abs(),(value.low-previous).abs()],axis=1).max(axis=1)
        value["atr14"]=tr.rolling(14,min_periods=14).mean()
        value["range"]=(value.high-value.low).replace(0.,np.nan)
        value["close_location"]=divide(value.close-value.low,value["range"]).clip(0,1).fillna(.5)
        value["rvol20"]=divide(value.volume,value.volume.rolling(20,min_periods=5).mean()).fillna(0.)
        value["large_delta_ratio_50k"]=divide(value.agg_large_delta_quote_50k,value.agg_trade_quote_volume).clip(-1.,1.)
        value["large_sell_p95_240"]=value.agg_large_sell_quote_50k.rolling(240,min_periods=120).quantile(.95).shift(1)
        value["oi_pct_6"]=value.open_interest.pct_change(6,fill_method=None)
        value["oi_pct_24"]=value.open_interest.pct_change(24,fill_method=None)
        value["funding_z_48"]=divide(value.funding_rate-value.funding_rate.rolling(48,min_periods=12).mean(),value.funding_rate.rolling(48,min_periods=12).std())
        for span in (24,96):
            value["ema"+str(span)]=value.close.ewm(span=span,adjust=False,min_periods=span).mean()
        value["z48"]=divide(value.close-value.close.rolling(48,min_periods=48).mean(),value.close.rolling(48,min_periods=48).std())
        low=value.low.rolling(48,min_periods=48).min().shift(1)
        high=value.high.rolling(48,min_periods=48).max().shift(1)
        value["range_position48"]=divide(value.close-low,high-low).clip(0,1)
        value["range20_mean"]=value["range"].rolling(20,min_periods=5).mean()
        value["flow_delta"]=divide(value.agg_large_delta_quote_10k,value.agg_trade_quote_volume).fillna(value.delta_ratio)
        value["atr_pct"]=divide(value.atr14,value.close)
        value["compression_ratio96"]=divide(value.atr_pct,value.atr_pct.shift(1).rolling(96,min_periods=48).median())
        value["flow_z48"]=divide(value.flow_delta-value.flow_delta.rolling(48,min_periods=24).mean(),value.flow_delta.rolling(48,min_periods=24).std())
        value["return24"]=value.close.pct_change(24,fill_method=None)
        regime=build_regime_table(value,stable=True)
        for name in ("efficiency_96","atr_14","atr_rank_240","shock_ratio","regime_id"):
            value[name]=regime[name]
        frames[symbol]=value
    returns=pd.DataFrame({s:f.return24 for s,f in frames.items()})
    basket=returns.median(axis=1,skipna=False)
    for symbol,value in frames.items():
        value["peer_basket_return_24"]=basket
        value["relative_strength_24"]=returns[symbol]-basket
        value.attrs["three_reference_feature_contract"]=dict(schema_version="three_reference_features_v1",
            available_at=decision.isoformat(),feature_schema_hashes=dict(schema_hashes),
            decision_available_at=pd.Timestamp(ready_at or decision).isoformat(),
            source_health={name:"fresh" for name in ("ohlcv","aggtrade_large_flow","oi","funding")})
    return frames
