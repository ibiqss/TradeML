import asyncio
from types import SimpleNamespace
import pytest
from live_trading.core.reference_funding_reconcile import reconcile
from live_trading.core.reference_market_store import ReferenceMarketStore


def test_exhaustive_empty_response_is_bounded_not_unlimited_coverage(tmp_path):
    store=ReferenceMarketStore(tmp_path/'market.sqlite3')
    calls=[]
    async def get(*args,**kwargs): calls.append(kwargs);return []
    proof=asyncio.run(reconcile(SimpleNamespace(get=get),store,'BTCUSDT',start='2026-09-08T01:00Z',now='2026-09-08T02:00Z'))
    assert proof['end']=='2026-09-08T01:58:00+00:00'
    assert proof['settlement_count']==0
    assert len(calls)==1


def test_failed_request_cannot_certify_funding(tmp_path):
    store=ReferenceMarketStore(tmp_path/'market.sqlite3')
    async def get(*args,**kwargs): raise RuntimeError('unavailable')
    with pytest.raises(RuntimeError):
        asyncio.run(reconcile(SimpleNamespace(get=get),store,'BTCUSDT',start='2026-09-08T01:00Z',now='2026-09-08T02:00Z'))
    assert store.status('funding_coverage:BTCUSDT') is None
