"""Explicit retrospective source recovery; never real-time receipt evidence."""
from datetime import datetime,timezone
import pandas as pd
from .reference_sources import align_reference_sources


async def recover_hour(rest,store,*,bar_open):
    from data.reference_flow_tail import collect
    opened=pd.Timestamp(bar_open)
    if opened.tzinfo is None or opened!=opened.floor('h'):
        raise ValueError('recovery whole-hour UTC required')
    closed=opened+pd.Timedelta(hours=1)
    if closed>=pd.Timestamp.now(tz='UTC'):
        raise ValueError('recovery requires a past closed hour')
    start,end=int(opened.timestamp()*1000),int(closed.timestamp()*1000)
    result={}
    for symbol in ('BTC','ETH','SOL'):
        key=symbol+'USDT'
        cached=store.read('recovered_hour',key,since=opened.isoformat())
        cached=next((r for r in cached if pd.Timestamp(r['event_time'])==opened),None)
        if cached:
            payload=cached['payload']
        else:
            candles=await rest.get('/fapi/v1/klines',symbol=key,interval='1h',startTime=start,endTime=end-1,limit=1)
            if len(candles)!=1 or candles[0][0]!=start or candles[0][6]+1!=end:
                raise RuntimeError('RECOVERY_CANDLE_BOUNDARY_MISSING')
            k=candles[0]
            existing=store.read('flow_1h',key,since=opened.isoformat())
            flow=next((r['payload'] for r in existing if pd.Timestamp(r['event_time'])==opened and r['payload'].get('coverage_verified') is True),None)
            if flow is None:
                bars,proof=await collect(rest,key,start,end)
                flow=next(b for b in bars if pd.Timestamp(b['bar_open'])==opened)
            else: proof=dict(source='PERSISTED_CONTIGUOUS_COLLECTOR')
            oi=await rest.get('/futures/data/openInterestHist',symbol=key,period='5m',startTime=end,endTime=end,limit=1)
            if len(oi)!=1 or int(oi[0]['timestamp'])!=end:
                raise RuntimeError('RECOVERY_EXACT_OI_BOUNDARY_MISSING')
            funding=await rest.get('/fapi/v1/fundingRate',symbol=key,startTime=start-9*3600000,endTime=start,limit=100)
            funding=[r for r in funding if int(r['fundingTime'])<=start]
            if not funding: raise RuntimeError('RECOVERY_FUNDING_MISSING')
            payload=dict(candle=k,flow=flow,flow_proof=proof,oi=oi[0],funding=funding,
                mode='RETROSPECTIVE_RECOVERY_NOT_LIVE_RECEIPT',allow_live_entry=False)
            store.record('recovered_hour',key,opened.isoformat(),datetime.now(timezone.utc).isoformat(),payload)
        k,flow,oi,funding=payload['candle'],payload['flow'],payload['oi'],payload['funding']
        volume=float(k[5])
        candles=pd.DataFrame([dict(open=float(k[1]),high=float(k[2]),low=float(k[3]),close=float(k[4]),
            volume=volume,delta_ratio=(2*float(k[9])-volume)/volume if volume else 0.,available_at=closed)],index=[opened])
        flow=pd.DataFrame([dict(flow,available_at=closed)],index=[opened])
        oi=pd.DataFrame([dict(open_interest=float(oi['sumOpenInterest']),available_at=closed)],index=[closed])
        funding=pd.DataFrame([dict(funding_rate=float(r['fundingRate']),
            available_at=pd.to_datetime(r['fundingTime'],unit='ms',utc=True)) for r in funding],
            index=pd.to_datetime([r['fundingTime'] for r in funding],unit='ms',utc=True)).sort_index()
        result[symbol]=align_reference_sources(candles,flow,oi,funding,decision_at=closed,context_policy='frozen_archive_end_v2')
        result[symbol]['recovery_mode']='RETROSPECTIVE_RECOVERY_NOT_LIVE_RECEIPT'
    return result
