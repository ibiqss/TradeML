"""Executable public-quote paper fills, not claimed exchange executions."""
import math
import hashlib
import json
from datetime import datetime,timezone,timedelta


def stamp(value):
    parsed=datetime.fromisoformat(str(value).replace("Z","+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("quote timestamp timezone required")
    return parsed.astimezone(timezone.utc)


def _canonical_bytes(payload):
    return json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def quote_source_evidence(quote,*,symbol=None):
    """Content-address the exact public quote/depth payload used for a paper fill."""
    if not isinstance(quote,dict):
        raise ValueError('quote mapping required')
    declared=quote.get('_source_evidence')
    raw=(declared.get('payload') if isinstance(declared,dict) else
         {key:value for key,value in quote.items() if key!='_source_evidence'})
    if not isinstance(raw,dict):
        raise ValueError('quote source payload mapping required')
    digest=hashlib.sha256(_canonical_bytes(raw)).hexdigest()
    if isinstance(declared,dict):
        if (declared.get('payload_sha256')!=digest or not isinstance(declared.get('snapshot_id'),str)
                or not declared.get('snapshot_id')):
            raise ValueError('quote source snapshot identity/hash mismatch')
        for field in ('event_time','received_at','bids','asks'):
            if quote.get(field)!=raw.get(field):
                raise ValueError('quote differs from immutable source snapshot')
        snapshot_id=declared['snapshot_id']
        source_kind=declared.get('source_kind','REFERENCE_MARKET_STORE')
        source_type=declared.get('source_type')
    else:
        normalized=str(symbol or '').strip().upper().replace('/','').replace(':USDT','')
        if normalized and not normalized.endswith('USDT'):
            normalized+='USDT'
        identity=_canonical_bytes({'schema_version':'observed_quote_source_v1',
                                   'symbol':normalized,'payload_sha256':digest})
        snapshot_id='observed-quote-v1:'+hashlib.sha256(identity).hexdigest()
        source_kind='OBSERVED_QUOTE_INPUT'
        source_type=None
    return {
        'snapshot_id':snapshot_id,
        'payload_sha256':digest,
        'source_kind':str(source_kind),
        'source_type':source_type,
        'payload':raw,
    }


def quote_fill(quote,*,side,action,now,decision_at,planned_at,notional=100.,quantity=None,clock_offset_seconds=0.0,
               symbol=None,decision_id=None,paper_intent_id=None):
    if side not in {"LONG","SHORT"} or action not in {"ENTRY","EXIT"}:
        raise ValueError("invalid quote fill direction")
    time=stamp(now)
    try:
        offset=float(clock_offset_seconds)
        if not math.isfinite(offset) or abs(offset)>5:
            offset=0.0
    except (TypeError,ValueError):
        offset=0.0
    effective_time=time+timedelta(seconds=offset)
    eligible=max(stamp(decision_at),stamp(planned_at))
    if effective_time<eligible:
        return {"status":"PENDING","reason":"NOT_DUE"}
    if action=="ENTRY" and (effective_time-stamp(planned_at)).total_seconds()>60:
        return {"status":"MISSED_ENTRY","reason":"ENTRY_DEADLINE"}
    event,received=stamp(quote["event_time"]),stamp(quote["received_at"])
    effective_received=received+timedelta(seconds=offset)
    if not eligible<=effective_received<=effective_time or not 0<=(effective_time-event).total_seconds()<=2 or not 0<=(time-received).total_seconds()<=2:
        return {"status":"PENDING","reason":"NO_FRESH_POST_DECISION_QUOTE"}
    bids,asks=quote.get('bids'),quote.get('asks')
    if not bids or not asks:
        return {"status":"PENDING","reason":"EMPTY_DEPTH"}
    bid,ask=float(bids[0][0]),float(asks[0][0])
    if not math.isfinite(bid) or not math.isfinite(ask) or bid<=0 or ask<=0 or bid>ask:
        raise ValueError('crossed/invalid quote')
    buy=(side=="LONG")== (action=="ENTRY")
    levels=quote["asks" if buy else "bids"]
    if not levels:
        return {"status":"PENDING","reason":"EMPTY_DEPTH"}
    last=None
    available=[]
    for price,size in levels:
        price,size=float(price),float(size)
        if not math.isfinite(price) or not math.isfinite(size) or price<=0 or size<0:
            raise ValueError("invalid quote levels")
        if last is not None and (price<last if buy else price>last):
            raise ValueError("unsorted quote levels")
        available.append((price,size))
        last=price
    # Entry fixed reference notional is spent across levels. Exit quantity
    # is the exact quantity from entry, not a fresh $100 buy/sell.
    if quantity is None:
        if action!="ENTRY" or not math.isfinite(notional) or notional<=0:
            raise ValueError("exit quantity / positive entry notional required")
        remaining=notional
        filled=cash=0.
        for price,size in available:
            used=min(size,remaining/price)
            filled+=used
            cash+=used*price
            remaining-=used*price
    else:
        if not math.isfinite(quantity) or quantity<=0:
            raise ValueError("invalid fill quantity")
        remaining=quantity
        filled=cash=0.
        for price,size in available:
            used=min(size,remaining)
            filled+=used
            cash+=used*price
            remaining-=used
    if remaining>1e-9:
        return {"status":"PENDING","reason":"INSUFFICIENT_DEPTH","available_quantity":filled}
    evidence=quote_source_evidence(quote,symbol=symbol)
    return dict(status="FILLED",fill_type="OBSERVED_QUOTE_PAPER",quantity=filled,notional=cash,
                vwap=cash/filled,fill_time=received.isoformat(),event_time=event.isoformat(),
                latency_seconds=(received-stamp(planned_at)).total_seconds(),
                spread_already_in_price=True,exchange_execution=False,
                decision_id=decision_id,paper_intent_id=paper_intent_id,
                source_quote_snapshot_id=evidence['snapshot_id'],
                source_quote_sha256=evidence['payload_sha256'],
                source_quote_kind=evidence['source_kind'])
