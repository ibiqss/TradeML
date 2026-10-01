from datetime import datetime,timezone
from live_trading.core.reference_market_store import ReferenceMarketStore
from live_trading.core.reference_retention import prune_market


def test_retention_protects_recovery_and_unrelated_evidence(tmp_path):
    store=ReferenceMarketStore(tmp_path/'market.sqlite3')
    old='2026-01-01T00:00:00+00:00'
    retained='2026-01-03T00:00:00+00:00'
    for kind in ('candle_5m','candle_1h','funding','unknown_kind'):
        for stamp in (old,retained): store.record(kind,'BTC',stamp,stamp,dict(value=1))
    clock=datetime(2026,9,8,tzinfo=timezone.utc)
    assert prune_market(store,recovery_floor=None,now=clock)['deleted']==0
    assert prune_market(store,recovery_floor='2026-01-02T00:00:00Z',now=clock)['deleted']==3
    assert len(store.read('unknown_kind','BTC',since=old))==2
    assert len(store.read('candle_1h','BTC',since=old))==1
