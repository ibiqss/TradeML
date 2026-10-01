"""Fetch a separate public warmup tail without rewriting research archives.

Retrospective receipt is recorded as such. It is not evidence that these values
were received in real time at an earlier strategy decision.
"""
import argparse
import asyncio
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import pandas as pd
from data.historical_schema import normalize_frame
from data.microstructure import atomic_write_parquet
from live_trading.core.reference_collector import PublicREST,SYMBOLS


async def fetch_pages(rest,path,time_key,start,end,**params):
    cursor=start
    result=[]
    for _ in range(200):
        rows=await rest.get(path,startTime=cursor,endTime=end,limit=500,**params)
        if not rows: return result
        stamps=[int(row[time_key]) for row in rows]
        if stamps!=sorted(set(stamps)):
            raise RuntimeError("INVALID_BACKFILL_PAGE")
        page_size=len(rows)
        # OI can round startTime back to the preceding 5m boundary. Retain
        # only the requested range and do not count the overlap a second time.
        rows=[row for row in rows if cursor<=int(row[time_key])<=end]
        if not rows:
            raise RuntimeError("BACKFILL_PAGE_NO_FORWARD_PROGRESS")
        result.extend(rows)
        cursor=int(rows[-1][time_key])+1
        if cursor>end or page_size<500: return result
    raise RuntimeError("BACKFILL_PAGE_BUDGET_EXHAUSTED")


async def fetch_oi(rest,symbol,start,end):
    # Unlike klines, a wide OI interval may return the LAST limit records.
    # A <=24h window fits all 5m records, so neither truncation nor a rounded
    # inclusive start can silently remove most of the requested history.
    result=[]
    cursor=(start+299999)//300000*300000
    while cursor<=end:
        bound=min(end,cursor+86400000-1)
        rows=await rest.get("/futures/data/openInterestHist",symbol=symbol,period="5m",
                            startTime=cursor,endTime=bound,limit=500)
        rows=[row for row in rows if cursor<=int(row["timestamp"])<=bound]
        stamps=[int(row["timestamp"]) for row in rows]
        expected=list(range(cursor,bound//300000*300000+1,300000))
        if stamps!=expected:
            raise RuntimeError("OI_BACKFILL_COVERAGE_GAP:"+str(cursor))
        result.extend(rows)
        cursor=bound//300000*300000+300000
    return result


async def backfill(directory,start):
    root=Path(directory)
    if root.exists() and (root/"manifest.json").exists():
        raise FileExistsError("completed warmup snapshot is immutable; use a new directory")
    root.mkdir(parents=True,exist_ok=True)
    rest=PublicREST()
    clock=await rest.get("/fapi/v1/time")
    end=int(clock["serverTime"])
    start=int(pd.Timestamp(start).timestamp()*1000)
    receipt=datetime.now(timezone.utc).isoformat()
    outputs=[]
    def save(symbol,name,frame):
        if frame.empty: raise RuntimeError("EMPTY_BACKFILL:"+symbol+":"+name)
        path=root/(symbol+"_"+name+".parquet")
        atomic_write_parquet(frame,path)
        outputs.append(dict(path=path.name,rows=len(frame),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            first_received_at=receipt,mode="RETROSPECTIVE_WARMUP_NOT_LIVE_DECISION_EVIDENCE"))
        print(symbol,name,len(frame),flush=True)
    for symbol in SYMBOLS:
        for interval,step in (("1h",3600000),("5m",300000)):
            last_open=(end//step-1)*step
            rows=await fetch_pages(rest,"/fapi/v1/klines",0,start,last_open,symbol=symbol,interval=interval)
            frame=normalize_frame(pd.DataFrame([dict(timestamp=pd.to_datetime(r[0],unit="ms",utc=True),
                open=r[1],high=r[2],low=r[3],close=r[4],volume=r[5],quote_volume=r[7],
                num_trades=r[8],taker_buy_volume=r[9],taker_buy_quote_volume=r[10]) for r in rows]))
            if not (frame.timestamp.diff().dropna()==pd.Timedelta(milliseconds=step)).all():
                raise RuntimeError("CANDLE_BACKFILL_GAP")
            save(symbol,interval,frame)
        # OI uses period-end timestamps. Include the final closed hour's
        # boundary; excluding it leaves that hour's frozen feature incomplete.
        rows=await fetch_oi(rest,symbol,start,end//3600000*3600000)
        save(symbol,"open_interest_5m",pd.DataFrame([dict(timestamp=pd.to_datetime(r["timestamp"],unit="ms",utc=True),
             open_interest=float(r["sumOpenInterest"]),open_interest_value=float(r["sumOpenInterestValue"])) for r in rows]))
        rows=await fetch_pages(rest,"/fapi/v1/fundingRate","fundingTime",start,end,symbol=symbol)
        save(symbol,"funding",pd.DataFrame([dict(timestamp=pd.to_datetime(r["fundingTime"],unit="ms",utc=True),
             funding_rate=float(r["fundingRate"]),mark_price=float(r["markPrice"])) for r in rows]))
    manifest=dict(schema_version="reference_public_tail_v1",start_ms=start,end_ms=end,outputs=outputs,
        observation_permission=False,source="https://fapi.binance.com",credentials_used=False)
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    parser.add_argument("--start",default="2026-08-20T00:00:00Z")
    args=parser.parse_args()
    asyncio.run(backfill(args.output,args.start))
