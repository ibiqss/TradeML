"""Bounded public settlement reconciliation with receipt and range evidence."""
from datetime import datetime,timezone,timedelta
import hashlib
import json
import math


async def reconcile(rest,store,symbol,*,start,now):
    begin=datetime.fromisoformat(str(start).replace('Z','+00:00'))
    clock=datetime.fromisoformat(str(now).replace('Z','+00:00'))
    if begin.tzinfo is None or clock.tzinfo is None or begin>clock:
        raise ValueError('funding reconciliation UTC interval required')
    # Do not certify an empty query at a settlement which may not yet have
    # been published. Recent net remains incomplete until a later refresh.
    end=clock-timedelta(minutes=2)
    if begin>=end: return None
    cursor=int(begin.timestamp()*1000)
    end_ms=int(end.timestamp()*1000)
    records=[]
    complete=False
    for _ in range(100):
        rows=await rest.get('/fapi/v1/fundingRate',symbol=symbol,startTime=cursor,endTime=end_ms,limit=500)
        if not isinstance(rows,list) or any(not isinstance(row,dict) for row in rows):
            raise RuntimeError('INVALID_FUNDING_PAGE')
        stamps=[row.get('fundingTime') for row in rows]
        if any(type(t) is not int for t in stamps):
            raise RuntimeError('INVALID_FUNDING_PAGE')
        if stamps!=sorted(set(stamps)) or any(t<cursor or t>end_ms for t in stamps):
            raise RuntimeError('INVALID_FUNDING_PAGE')
        receipt=datetime.now(timezone.utc).isoformat()
        for row in rows:
            event=datetime.fromtimestamp(row['fundingTime']/1000,timezone.utc).isoformat()
            if row.get('symbol')!=symbol: raise RuntimeError('FUNDING_SYMBOL_MISMATCH')
            try:
                rate=float(row.get('fundingRate')); mark=float(row.get('markPrice'))
            except (TypeError,ValueError):
                raise RuntimeError('INVALID_FUNDING_VALUE') from None
            if not math.isfinite(rate) or not math.isfinite(mark) or mark<=0:
                raise RuntimeError('INVALID_FUNDING_VALUE')
            payload=dict(funding_rate=rate,mark_price=mark)
            store.record('funding',symbol,event,receipt,payload)
            records.append(dict(event_time=event,**payload))
        if len(rows)<500:
            complete=True
            break
        cursor=stamps[-1]+1
        if cursor>end_ms:
            complete=True
            break
    if not complete: raise RuntimeError('FUNDING_RECONCILIATION_PAGE_LIMIT')
    proof=dict(verified=True,start=begin.isoformat(),end=end.isoformat(),
        source='PUBLIC_REST_EXHAUSTIVE_RANGE_AS_OF_RECEIPT',settlement_count=len(records),
        records_sha256=hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        publication_delay_buffer_seconds=120)
    store.health('funding_coverage:'+symbol,datetime.now(timezone.utc).isoformat(),proof)
    return proof
