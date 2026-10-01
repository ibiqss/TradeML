import asyncio
import pytest
from data.reference_launch_backfill import fetch_pages,fetch_oi


def test_rounded_oi_start_deduplicates_without_truncating_page():
    class Rest:
        async def get(self,path,**kwargs):
            cursor=kwargs["startTime"]
            if cursor==0: return [{"t":t} for t in range(0,5000,10)]
            if cursor==4991: return [{"t":t} for t in range(4990,9990,10)]
            assert cursor==9981
            return [{"t":9980},{"t":9990}]
    rows=asyncio.run(fetch_pages(Rest(),"/fake","t",0,10000))
    assert [r["t"] for r in rows]==list(range(0,10000,10))


def test_no_progress_fails_not_partial_success():
    class Rest:
        async def get(self,*args,**kwargs): return [{"t":0}]
    with pytest.raises(RuntimeError,match="NO_FORWARD_PROGRESS"):
        asyncio.run(fetch_pages(Rest(),"/fake","t",1,100))


def test_oi_fetch_uses_small_proven_windows():
    class Rest:
        async def get(self,path,**params):
            assert params["endTime"]-params["startTime"]<86400000
            return [dict(timestamp=t) for t in range(params["startTime"],params["endTime"]+1,300000)]
    rows=asyncio.run(fetch_oi(Rest(),"BTCUSDT",0,2*86400000-1))
    assert len(rows)==576


def test_oi_gap_is_not_success():
    class Rest:
        async def get(self,*args,**kwargs): return []
    with pytest.raises(RuntimeError,match="OI_BACKFILL_COVERAGE_GAP"):
        asyncio.run(fetch_oi(Rest(),"BTCUSDT",0,86400000-1))
