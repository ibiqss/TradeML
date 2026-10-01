"""Bounded same-day aggregate backfill with both boundary and ID evidence."""
import argparse
import asyncio
import json
from pathlib import Path
import pandas as pd
from data.microstructure import atomic_write_parquet
from live_trading.core.reference_collector import PublicREST,SYMBOLS
from live_trading.core.reference_flow_stream import ReferenceFlowStream


async def collect(rest,symbol,start,end):
    if start%3600000 or end%3600000 or not start<end:
        raise ValueError("closed whole-hour range required")
    first=await rest.get("/fapi/v1/aggTrades",symbol=symbol,startTime=start,
                         endTime=min(end-1,start+3599999),limit=1000)
    if not first or int(first[0]["T"])<start:
        raise RuntimeError("FLOW_START_BOUNDARY_MISSING")
    prior=await rest.get("/fapi/v1/aggTrades",symbol=symbol,fromId=int(first[0]["a"])-1,limit=1)
    if not prior or prior[0]["a"]!=first[0]["a"]-1 or int(prior[0]["T"])>=start:
        raise RuntimeError("FLOW_FIRST_ID_NOT_PROVEN")
    stream=ReferenceFlowStream()
    stream.accept(prior[0])
    # A known predecessor before start plus contiguous IDs proves the first
    # requested bucket too; this is not a partial WebSocket bootstrap.
    stream.state["complete_start"]=start
    bars=[]
    page=first
    for page_number in range(5000):
        if not page:
            raise RuntimeError("FLOW_END_BOUNDARY_NOT_REACHED")
        for trade in page:
            bars.extend(stream.accept(trade))
            if int(trade["T"])>=end:
                selected=[bar for bar in bars if start<=int(pd.Timestamp(bar["bar_open"]).timestamp()*1000)<end]
                if len(selected)!=(end-start)//3600000 or not all(b["coverage_verified"] for b in selected):
                    raise RuntimeError("FLOW_HOURLY_COVERAGE_INCOMPLETE")
                return selected,dict(first_id=first[0]["a"],prior_id=prior[0]["a"],
                    end_boundary_id=trade["a"],pages=page_number+1,source="PUBLIC_REST_CONTIGUOUS_IDS")
        page=await rest.get("/fapi/v1/aggTrades",symbol=symbol,fromId=stream.state["last_id"]+1,limit=1000)
    raise RuntimeError("FLOW_BACKFILL_PAGE_BUDGET_EXHAUSTED")


async def main(args):
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    start,end=(int(pd.Timestamp(value).timestamp()*1000) for value in (args.start,args.end))
    rest=PublicREST()
    for symbol in SYMBOLS:
        output=root/(symbol+"_aggtrades_1h.parquet")
        if output.exists(): raise FileExistsError("immutable flow tail already exists")
        bars,evidence=await collect(rest,symbol,start,end)
        frame=pd.DataFrame(bars).rename(columns={"bar_open":"timestamp"})
        frame["timestamp"]=pd.to_datetime(frame.timestamp,utc=True).dt.tz_localize(None)
        for suffix in ("10k","50k"):
            frame["agg_large_delta_quote_"+suffix]=frame["agg_large_buy_quote_"+suffix]-frame["agg_large_sell_quote_"+suffix]
        atomic_write_parquet(frame,output)
        (root/(symbol+"_coverage.json")).write_text(json.dumps(dict(start_ms=start,end_ms=end,**evidence),indent=2),encoding="utf-8")
        print(symbol,len(frame),evidence["pages"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--start",required=True)
    parser.add_argument("--end",required=True)
    parser.add_argument("--output",required=True)
    asyncio.run(main(parser.parse_args()))
