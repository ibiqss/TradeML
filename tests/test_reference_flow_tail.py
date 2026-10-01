import asyncio
import pytest
from data.reference_flow_tail import collect


def trade(i,t): return dict(a=i,T=t,p="100",q="1",m=False)


def test_rest_boundaries_attest_first_hour():
    class Rest:
        async def get(self,path,**params):
            if "startTime" in params: return [trade(2,3600000),trade(3,3600100)]
            if params["fromId"]==1: return [trade(1,3599999)]
            return [trade(4,7200000)]
    bars,evidence=asyncio.run(collect(Rest(),"BTCUSDT",3600000,7200000))
    assert len(bars)==1 and bars[0]["coverage_verified"]
    assert bars[0]["agg_trade_count"]==2
    assert evidence["end_boundary_id"]==4


def test_missing_beginning_cannot_be_certified():
    class Rest:
        async def get(self,path,**params):
            return [trade(2,3600200)] if "startTime" in params else [trade(1,3600100)]
    with pytest.raises(RuntimeError,match="FLOW_FIRST_ID_NOT_PROVEN"):
        asyncio.run(collect(Rest(),"BTCUSDT",3600000,7200000))
