"""Closed-bar features + finite declarative conditions; no outcome inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import feature_names
from analysis.strategy_factory.regime_contract import build_regime_table
from analysis.strategy_factory.research_governance import digest

HOUR = pd.Timedelta(hours=1)


def check_grid(frame):
    if not isinstance(frame.index,pd.DatetimeIndex) or frame.index.tz is None or frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("unique UTC-aware ordered candles required")
    if len(frame)>1 and not (frame.index.to_series().diff().dropna()==HOUR).all():
        raise ValueError("NON_COMPARABLE: candle gap")
    price=frame[["open","high","low","close"]].to_numpy(dtype=float)
    if not np.isfinite(price).all() or (price<=0).any(): raise ValueError("invalid OHLC")
    if ((frame.high<frame[["open","close","low"]].max(axis=1)) | (frame.low>frame[["open","close","high"]].min(axis=1))).any():
        raise ValueError("invalid candle range")


def asof_series(events, times, *, column, max_age):
    """Events use real availability timestamps; never backfill missing future context."""
    if not events.index.is_unique or not events.index.is_monotonic_increasing or events.index.tz is None:
        raise ValueError("context timestamps must be unique, ordered, timezone-aware")
    right=events[[column]].copy();right.index=right.index.tz_convert("UTC").as_unit("ns")
    joined=pd.merge_asof(pd.DataFrame({"at":times.tz_convert("UTC").as_unit("ns")}),right.reset_index(names="observed_at"),
                         left_on="at",right_on="observed_at",direction="backward",tolerance=max_age)
    return pd.Series(joined[column].to_numpy(dtype=float),index=times)


def build_features(raw):
    """raw columns: candles, flow_delta_raw, open_interest, funding_rate_raw.

    Context columns must have been point-in-time joined by the snapshot loader.
    No model is fit here; rolling/EMA calculations use current closed bar only.
    """
    result={}
    returns={s:f.close.pct_change(24,fill_method=None) for s,f in raw.items()}
    basket=pd.DataFrame(returns)
    for symbol,frame in raw.items():
        check_grid(frame)
        close=frame.close; span=(frame.high-frame.low).replace(0,np.nan)
        previous=close.shift(1)
        atr=pd.concat([span,(frame.high-previous).abs(),(frame.low-previous).abs()],axis=1).max(axis=1).rolling(14,min_periods=14).mean()
        value=frame[["open","high","low","close","volume"]].copy();value.attrs={}
        for n in (1,3,6,12,24,48): value[f"return_{n}"]=close.pct_change(n,fill_method=None)
        lo=frame.low.rolling(48,min_periods=48).min();hi=frame.high.rolling(48,min_periods=48).max()
        value["range_position_48"]=(close-lo)/(hi-lo).replace(0,np.nan)
        value["close_location"]=(close-frame.low)/span
        value["upper_wick"]=(frame.high-frame[["open","close"]].max(axis=1))/span
        value["lower_wick"]=(frame[["open","close"]].min(axis=1)-frame.low)/span
        value["volume_ratio_24"]=frame.volume/frame.volume.rolling(24,min_periods=24).mean().replace(0,np.nan)
        value["atr_pct"]=atr/close
        value["atr_rank_240"]=value.atr_pct.rolling(240,min_periods=240).rank(pct=True)
        value["efficiency_96"]=(close-close.shift(96)).abs()/close.diff().abs().rolling(96,min_periods=96).sum().replace(0,np.nan)
        value["shock_ratio"]=span/atr.shift(1).replace(0,np.nan)
        ema=close.ewm(span=24,adjust=False,min_periods=24).mean()
        value["ema_gap_24"]=close/ema-1
        value["ema_slope_12"]=ema/ema.shift(12)-1
        value["compression_24_96"]=span.rolling(24,min_periods=24).mean()/span.rolling(96,min_periods=96).mean().replace(0,np.nan)
        vwap=(close*frame.volume).rolling(24,min_periods=24).sum()/frame.volume.rolling(24,min_periods=24).sum().replace(0,np.nan)
        value["vwap_gap_24"]=close/vwap-1  # close-volume proxy, not tick VWAP
        value["flow_delta"]=frame.flow_delta_raw
        value["flow_mean_6"]=frame.flow_delta_raw.rolling(6,min_periods=6).mean()
        for n in (6,24): value[f"oi_change_{n}"]=frame.open_interest.pct_change(n,fill_method=None)
        value["funding_rate"]=frame.funding_rate_raw
        peers=basket.drop(columns=symbol).reindex(frame.index)
        value["peer_return_24"]=peers.mean(axis=1).where(peers.notna().all(axis=1))
        value["relative_return_24"]=value.return_24-value.peer_return_24
        value["breadth_24"]=(basket.reindex(frame.index)>0).mean(axis=1).where(basket.reindex(frame.index).notna().all(axis=1))
        regimes=build_regime_table(frame,stable=True)
        value["regime_id"]=regimes.regime_id
        result[symbol]=value.replace([np.inf,-np.inf],np.nan)
    return result


def fit_thresholds(proposal, frames, start, cutoff, horizon):
    """Quantiles fit anew on each symbol/regime TRAIN slice. No PnL/targets."""
    quantiles={}
    def collect(node):
        if isinstance(node,dict):
            if "quantile" in node: quantiles[digest(node)]=node
            for v in node.values(): collect(v)
        elif isinstance(node,list):
            for v in node:collect(v)
    collect(proposal)
    output={}
    for symbol,frame in frames.items():
        # N+1 entry, H-bar close outcome available N+H+1. Purge is
        # conservatively based on max horizon, not realized early exits.
        mask=(frame.index>=start)&(frame.index+HOUR*(horizon+1)<cutoff)&frame.regime_id.eq(proposal["regime"])
        values={}
        for key,node in quantiles.items():
            sample=frame[node["feature"]].shift(node["lag"]).loc[mask].dropna()
            if len(sample)<40:raise ValueError("insufficient finite train rows for quantile")
            values[key]=float(sample.quantile(node["quantile"]))
        output[symbol]=dict(values=values,train_rows=int(mask.sum()),
                            latest_training_feature=frame.index[mask][-1].isoformat() if mask.any() else None,
                            latest_possible_outcome=(frame.index[mask][-1]+HOUR*(horizon+1)).isoformat() if mask.any() else None)
    return output


def operand(value,frame,thresholds):
    if isinstance(value,(float,int)):return pd.Series(float(value),index=frame.index)
    if "quantile" in value:return pd.Series(thresholds[digest(value)],index=frame.index)
    return frame[value["feature"]].shift(value["lag"])


def evaluate_rule(node,frame,thresholds):
    """Missing stays false even in invalidation; caller additionally requires coverage."""
    if "all" in node or "any" in node:
        key="all" if "all" in node else "any"
        parts=pd.concat([evaluate_rule(n,frame,thresholds) for n in node[key]],axis=1)
        return parts.all(axis=1) if key=="all" else parts.any(axis=1)
    if "within" in node:
        return evaluate_rule(node["rule"],frame,thresholds).rolling(node["within"],min_periods=node["within"]).max().eq(1)
    left,right=operand(node["left"],frame,thresholds),operand(node["right"],frame,thresholds)
    valid=left.notna()&right.notna()
    op=node["op"]
    if op in {"gt","ge","lt","le"}:value=getattr(left,op)(right)
    elif op=="cross_above":value=left.gt(right)&left.shift(1).le(right.shift(1))
    else:value=left.lt(right)&left.shift(1).ge(right.shift(1))
    return (valid&value).fillna(False)


def generate(proposal,frames,trained):
    output={}
    required=feature_names(proposal)
    for symbol,frame in frames.items():
        thresholds=trained[symbol]["values"]
        signal=frame.regime_id.eq(proposal["regime"])
        for key in ("setup","trigger","confirmation"):
            signal &= evaluate_rule(proposal[key],frame,thresholds)
        signal &= ~evaluate_rule(proposal["invalidation"],frame,thresholds)
        def known(node):
            if isinstance(node,dict):
                if "within" in node:
                    return known(node["rule"]).rolling(node["within"],min_periods=node["within"]).min().eq(1)
                if node.get("op") in {"cross_above","cross_below"}:
                    valid=known(node["left"])&known(node["right"])
                    return valid&valid.shift(1,fill_value=False)
                if "feature" in node:
                    return frame[node["feature"]].shift(node["lag"]).notna()
                parts=[known(v) for v in node.values()]
                return pd.concat(parts,axis=1).all(axis=1)
            if isinstance(node,list):return pd.concat([known(v) for v in node],axis=1).all(axis=1)
            return pd.Series(True,index=frame.index)
        signal &= frame[sorted(required)].notna().all(axis=1)&known(proposal)
        output[symbol]=signal
    return output


def prefix_audit(raw,proposal,trained,checkpoints):
    full=build_features(raw); original=generate(proposal,full,trained); failures=[]
    for end in checkpoints:
        prefix=build_features({s:f.loc[:end].copy() for s,f in raw.items()})
        signals=generate(proposal,prefix,trained)
        for symbol,frame in prefix.items():
            columns=sorted(feature_names(proposal))
            a=full[symbol].loc[frame.index,columns].to_numpy(dtype=float)
            b=frame[columns].to_numpy(dtype=float)
            if not np.allclose(a,b,equal_nan=True,atol=1e-12,rtol=1e-12) or not signals[symbol].equals(original[symbol].loc[frame.index]):
                failures.append(dict(symbol=symbol,cutoff=str(end)))
    return dict(status="PASS" if not failures else "FAIL",checkpoints=[str(v) for v in checkpoints],failures=failures,
                scope="feature and declarative signal prefix invariance; historical publication latency remains source-limited")
