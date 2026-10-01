"""Conservative historical trade-price proxy, explicitly not a bid/ask fill."""
from datetime import datetime,timezone,timedelta
import math
from .reference_quotes import stamp


async def estimate(rest,subject,*,action,recovered_at):
    planned=stamp(subject['entry_due_at' if action=='ENTRY' else 'planned_exit_time'])
    ready=stamp(subject['decision_available_at' if action=='ENTRY' else 'exit_decision_available_at'])
    eligible=max(planned,ready)
    actual=stamp(recovered_at)
    if actual<=eligible: raise ValueError('historical recovery clock required')
    end=min(actual,planned+timedelta(seconds=60) if action=='ENTRY' else eligible+timedelta(seconds=60))
    if end<=eligible:
        return dict(status='MISSED_ENTRY' if action=='ENTRY' else 'UNRESOLVED',reason='NO_RECOVERY_WINDOW')
    symbol=subject['symbol'].replace('/','').replace(':USDT','')
    rows=await rest.get('/fapi/v1/aggTrades',symbol=symbol,startTime=math.ceil(eligible.timestamp()*1000),
        endTime=int(end.timestamp()*1000),limit=1)
    if not rows:
        # Empty historical trades do not prove an absent quote or cancelled
        # position. Leave the existing pending/open lifecycle unresolved.
        return dict(status='UNRESOLVED',reason='HISTORICAL_FILL_EVIDENCE_MISSING')
    row=rows[0]
    when=datetime.fromtimestamp(int(row['T'])/1000,timezone.utc)
    if not eligible<=when<=end: raise ValueError('recovered fill chronology mismatch')
    buy=(subject['side']=='LONG')==(action=='ENTRY')
    raw=float(row['p'])
    if not math.isfinite(raw) or raw<=0: raise ValueError('invalid recovery price')
    # Fixed disclosed adverse proxy, not calibrated impact or observed spread.
    price=raw*(1+(.0005 if buy else -.0005))
    quantity=100/price if action=='ENTRY' else float(subject['observed_entry_fill']['quantity'])
    return dict(status='FILLED',fill_type='RECOVERED_ESTIMATED_FILL',quantity=quantity,
        notional=quantity*price,vwap=price,fill_time=when.isoformat(),event_time=when.isoformat(),
        recovered_at=actual.isoformat(),latency_seconds=(when-planned).total_seconds(),
        raw_trade_price=raw,aggregate_id=int(row['a']),proxy_adverse_bps=5.,
        quote_depth_proven=False,spread_already_in_price=False,exchange_execution=False,
        evidence_source='PUBLIC_AGGTRADE_PRICE_NOT_ORDERBOOK')
