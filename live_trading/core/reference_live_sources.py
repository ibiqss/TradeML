"""Read actual receipt-bounded collector evidence for one synchronous hour.

This boundary cannot use retrospective warmup files as observed live input.
The worker commits a feature checkpoint only after all three rows succeed.
"""
import pandas as pd
from collections.abc import Mapping
from .reference_sources import align_reference_sources,SOURCE_COMPLETION_WINDOW_SECONDS

SYMBOLS=("BTC","ETH","SOL")
class SourceCompletionPending(RuntimeError):
    def __init__(self,diagnostics):
        self.diagnostics=diagnostics
        super().__init__('WAITING_DATA: '+','.join(d['symbol']+':'+d['code'] for d in diagnostics))


def frame(records, *, symbol=None, interval=None):
    rows=[]
    for record in records:
        if not isinstance(record,Mapping) or not isinstance(record.get("payload"),Mapping):
            raise ValueError("SOURCE_PAYLOAD_MAPPING_REQUIRED")
        payload=dict(record["payload"])
        event_time=pd.Timestamp(record.get("event_time"))
        received_at=pd.Timestamp(record.get("first_received_at"))
        if event_time.tzinfo is None or received_at.tzinfo is None:
            raise ValueError("SOURCE_TIMESTAMP_TIMEZONE_REQUIRED")
        event_time=event_time.tz_convert("UTC")
        received_at=received_at.tz_convert("UTC")
        if interval is not None:
            if symbol is not None:
                for field in ("symbol","s"):
                    if field in payload and payload[field]!=symbol:
                        raise ValueError("SOURCE_SYMBOL_MISMATCH")
            for field in ("interval","i"):
                if field in payload and payload[field]!=interval:
                    raise ValueError("SOURCE_INTERVAL_MISMATCH")
            if "bar_open" not in payload or "bar_close" not in payload:
                raise ValueError("SOURCE_BAR_BOUNDARY_MISSING")
            bar_open=pd.Timestamp(payload["bar_open"])
            bar_close=pd.Timestamp(payload["bar_close"])
            if bar_open.tzinfo is None or bar_close.tzinfo is None:
                raise ValueError("SOURCE_BAR_BOUNDARY_TIMEZONE_REQUIRED")
            bar_open=bar_open.tz_convert("UTC")
            bar_close=bar_close.tz_convert("UTC")
            expected_close=event_time+pd.Timedelta(interval)
            if bar_open!=event_time:
                raise ValueError("SOURCE_BAR_OPEN_MISMATCH")
            if bar_close!=expected_close:
                raise ValueError("SOURCE_BAR_CLOSE_MISMATCH")
            if received_at<bar_close:
                raise ValueError("SOURCE_PRE_CLOSE_RECEIPT")
        rows.append({**payload,"timestamp":event_time,"available_at":received_at})
    if not rows:
        raise RuntimeError("WAITING_DATA: source records missing")
    result=pd.DataFrame(rows).set_index("timestamp").sort_index()
    if result.index.tz is None or not result.index.is_unique:
        raise RuntimeError("WAITING_DATA: source timestamps invalid")
    return result


def synchronous_hour(store,*,bar_open,now):
    opened=pd.Timestamp(bar_open)
    clock=pd.Timestamp(now)
    if opened.tzinfo is None or clock.tzinfo is None or opened!=opened.floor("h"):
        raise ValueError("UTC whole-hour source request required")
    closed=opened+pd.Timedelta(hours=1)
    if not closed<=clock<=closed+pd.Timedelta(seconds=SOURCE_COMPLETION_WINDOW_SECONDS):
        raise RuntimeError("WAITING_DATA: outside realtime completion window")
    result={}
    pending=[]
    for symbol in SYMBOLS:
        key=symbol+"USDT"
        source='candle_1h'
        try:
            candles=frame(store.read(source,key,since=opened.isoformat()),symbol=key,interval="1h")
            source='flow_1h'
            flow=frame(store.read(source,key,since=opened.isoformat()),symbol=key,interval="1h")
            if opened not in candles.index or opened not in flow.index:
                raise RuntimeError('MISSING_PEER_HOUR')
            candles,flow=candles.loc[[opened]],flow.loc[[opened]]
            if pd.Timestamp(candles.bar_close.iloc[0])!=closed or pd.Timestamp(flow.bar_close.iloc[0])!=closed:
                raise RuntimeError('SOURCE_CLOSE_MISMATCH')
            source='oi'
            # Historical OI is delayed by the exchange.  Prefer the separate
            # live snapshots when available, while retaining historical rows
            # as a bounded continuity fallback.
            oi_by_event={}
            for item in store.read('oi',key,since=(opened-pd.Timedelta(hours=1)).isoformat()):
                event_key=pd.Timestamp(item['event_time']).tz_convert('UTC').isoformat()
                oi_by_event[event_key]=item
            # Prefer a live snapshot if it shares an event timestamp with a
            # historical row. Deduplicate before frame(), which deliberately
            # rejects duplicate source timestamps.
            for item in store.read('oi_live',key,since=(opened-pd.Timedelta(hours=1)).isoformat()):
                event_key=pd.Timestamp(item['event_time']).tz_convert('UTC').isoformat()
                oi_by_event[event_key]=item
            oi=frame([oi_by_event[event] for event in sorted(oi_by_event)])
            if 'unit' not in oi or not oi.unit.eq('BASE_QUANTITY').all():
                raise RuntimeError('OI_UNIT_MISMATCH')
            eligible=oi.loc[(oi.index<=closed)&(pd.to_datetime(oi.available_at,utc=True)<=clock)]
            if eligible.empty:
                pending.append(dict(symbol=key,source=source,code='EXACT_OI_BOUNDARY_UNAVAILABLE',
                    expected_event_time=closed.isoformat(),checked_at=clock.isoformat(),
                    latest_received_event_time=(eligible.index.max().isoformat()
                        if len(eligible) else None)))
                continue
            source='funding'
            funding=frame(store.read(source,key,since=(opened-pd.Timedelta(hours=8)).isoformat()))
            source='source_alignment'
            result[symbol]=align_reference_sources(candles,flow,oi,funding,
                decision_at=closed,ready_at=clock,context_policy='live_asof_v1')
        except (RuntimeError,ValueError,TypeError,AttributeError):
            # No raw exception/API text. Preserve which peer/source failed;
            # still inspect the other peers, never return a partial batch.
            pending.append(dict(symbol=key,source=source,code='SOURCE_CONTRACT_NOT_READY',checked_at=clock.isoformat()))
    if pending: raise SourceCompletionPending(pending)
    return result
