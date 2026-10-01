"""Point-in-time joins for reference inputs; collectors supply evidence.

Never stamp an old observation with the current time to make it look fresh.
This does not certify an incomplete WebSocket history or download missing data.
"""
import pandas as pd

# The collector has a causal current-OI lane. Keep the live hourly decision
# contract at the planned 60 seconds; a missed live window becomes explicit
# recovery-only evidence instead of silently waiting six minutes. Retrospective
# recovery is a separate, explicitly labelled path.
SOURCE_COMPLETION_WINDOW_SECONDS=60


def indexed(frame, name):
    if not isinstance(frame.index,pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(name+" requires timezone-aware observation times")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(name+" observation times must be unique and ordered")
    out=frame.copy()
    out.index=out.index.tz_convert("UTC")
    return out


def validate_bar_identity(frame, name, *, interval=pd.Timedelta(hours=1)):
    """Validate optional persisted bar envelopes against their row keys."""
    expected_open=pd.Series(frame.index,index=frame.index)
    if "bar_open" in frame:
        raw=frame["bar_open"]
        actual=pd.to_datetime(raw,utc=True,errors="coerce")
        invalid=raw.notna() & actual.isna()
        mismatch=actual.notna() & actual.ne(expected_open)
        if invalid.any() or mismatch.any():
            raise RuntimeError(name+" bar_open identity mismatch")
    if "bar_close" in frame:
        raw=frame["bar_close"]
        actual=pd.to_datetime(raw,utc=True,errors="coerce")
        expected_close=expected_open+interval
        invalid=raw.notna() & actual.isna()
        mismatch=actual.notna() & actual.ne(expected_close)
        if invalid.any() or mismatch.any():
            raise RuntimeError(name+" bar_close identity mismatch")


def align_reference_sources(candles, flow, oi, funding, *, decision_at, ready_at=None, context_policy="close_asof_v1"):
    """Exact closed OHLCV/flow bars, backward as-of OI and funding snapshots.

    Candle and flow index = bar open. Snapshot index = observation/settlement.
    `available_at` is independent of that event time. Delayed publication may
    not be used retroactively. Flow requires per-row explicit coverage proof.
    """
    decision=pd.Timestamp(decision_at)
    if context_policy not in {"close_asof_v1","live_asof_v1","frozen_bucket_v1","frozen_archive_end_v2"}:
        raise ValueError("unknown reference context time policy")
    if decision.tzinfo is None:
        raise ValueError("decision timezone required")
    bars=indexed(candles,"OHLCV")
    validate_bar_identity(bars,"OHLCV")
    bars=bars.loc[bars.index+pd.Timedelta(hours=1)<=decision].copy()
    if bars.empty:
        raise RuntimeError("INCOMPLETE_RECOVERY: closed candles missing")
    closes=bars.index+pd.Timedelta(hours=1)
    # A delayed receipt is usable only at the recorded decision readiness,
    # never retroactively at the ideal hourly boundary. Older replay rows
    # retain their own readiness rather than inheriting today's wall clock.
    readiness=pd.Series(closes,index=bars.index)
    if "decision_available_at" in bars:
        readiness=pd.to_datetime(bars["decision_available_at"],utc=True,errors="coerce")
    if ready_at is not None:
        ready=pd.Timestamp(ready_at)
        if ready.tzinfo is None:
            raise ValueError("readiness timezone required")
        readiness.iloc[-1]=ready
    if readiness.isna().any() or ((readiness-closes)<pd.Timedelta(0)).any() or ((readiness-closes)>pd.Timedelta(seconds=SOURCE_COMPLETION_WINDOW_SECONDS)).any():
        raise RuntimeError("WAITING_DATA: decision completion window exceeded")
    bars["decision_available_at"]=readiness
    bars["source_context_policy"]=context_policy
    if "available_at" not in bars:
        raise RuntimeError("OHLCV availability evidence missing")
    bars["ohlcv_available_at"]=pd.to_datetime(bars.pop("available_at"),utc=True,errors="coerce")
    flow=indexed(flow,"flow").reindex(bars.index)
    if "coverage_verified" not in flow or not flow.coverage_verified.map(lambda x:type(x) is bool and x).all():
        raise RuntimeError("INCOMPLETE_RECOVERY: flow coverage not verified")
    if "available_at" not in flow:
        raise RuntimeError("flow availability evidence missing")
    bars["flow_available_at"]=pd.to_datetime(flow.available_at,utc=True,errors="coerce")
    validate_bar_identity(flow,"flow")
    for column in ("agg_trade_quote_volume","agg_large_sell_quote_50k"):
        bars[column]=flow[column]
    for threshold in ("10k","50k"):
        name="agg_large_delta_quote_"+threshold
        bars[name]=(flow[name] if name in flow else
                    flow["agg_large_buy_quote_"+threshold]-flow["agg_large_sell_quote_"+threshold])
    # Preserve native candle delta_ratio. AggTrade delta is a separate feature.
    for name,snapshots,value,ttl in (("oi",oi,"open_interest",pd.Timedelta(hours=1)),
                                    ("funding",funding,"funding_rate",pd.Timedelta(hours=8))):
        snapshots=indexed(snapshots,name)
        if "available_at" not in snapshots or value not in snapshots:
            raise RuntimeError(name+" source/availability missing")
        available=pd.to_datetime(snapshots.available_at,utc=True,errors="coerce")
        if available.isna().any() or (available<snapshots.index).any():
            raise RuntimeError(name+" invalid publication evidence")
        right=pd.DataFrame({"available":available,"observed":snapshots.index,value:snapshots[value]})
        right=right.sort_values(["available","observed"])
        cutoffs=closes
        if context_policy=="frozen_bucket_v1":
            # Match the frozen research equations: funding reindex at bar
            # OPEN; 5m OI is the last observation INSIDE the hourly bucket.
            # A close-boundary observation belongs to the next bucket.
            cutoffs=bars.index if name=="funding" else closes-pd.Timedelta(nanoseconds=1)
        elif context_policy=="frozen_archive_end_v2":
            # Current archive :55 bucket labels contain the REST observation
            # at the next :00. Inputs to v2 are observation-END normalized.
            # Preserve funding-at-open and require the exact OI boundary;
            # falling back to :55 would silently change frozen inputs.
            cutoffs=bars.index if name=="funding" else closes
        if ready_at is None and "decision_available_at" not in candles and context_policy in {"close_asof_v1","live_asof_v1"}:
            joined=pd.merge_asof(pd.DataFrame({"close_time":closes}),right,
                                 left_on="close_time",right_on="available",direction="backward")
        else:
            # Event time and receipt time have independent cutoffs. A new OI
            # event occurring AFTER this close cannot enter through the 60s
            # receipt allowance. Choose the latest known event, not a late
            # older publication that happens to arrive last.
            selected=[]
            for close,cutoff,ready in zip(closes,cutoffs,readiness):
                eligible=right.loc[(right.observed<=cutoff)&(right.available<=ready)].sort_values("observed")
                row=eligible.iloc[-1].to_dict() if len(eligible) else dict(available=pd.NaT,observed=pd.NaT,**{value:float("nan")})
                selected.append(dict(close_time=close,**row))
            joined=pd.DataFrame(selected)
        joined["observed"]=pd.to_datetime(joined.observed,utc=True)
        joined["available"]=pd.to_datetime(joined.available,utc=True)
        age=pd.Series(cutoffs)-joined.observed
        if context_policy=="frozen_archive_end_v2" and name=="oi" and not age.eq(pd.Timedelta(0)).all():
            raise RuntimeError("WAITING_DATA: exact frozen OI boundary missing")
        if joined[value].isna().any() or age.isna().any() or (age>ttl).any() or (age<pd.Timedelta(0)).any():
            raise RuntimeError("INCOMPLETE_RECOVERY: "+name+" missing/stale observations")
        bars[value]=joined[value].to_numpy()
        bars[name+"_available_at"]=pd.Series(joined.available.to_numpy(),index=bars.index)
    for name in ("ohlcv_available_at","flow_available_at"):
        available=bars[name]
        closes=bars.index+pd.Timedelta(hours=1)
        if available.isna().any() or (available>readiness).any() or (available<closes).any():
            raise RuntimeError("INCOMPLETE_RECOVERY: delayed/invalid "+name)
    return bars
