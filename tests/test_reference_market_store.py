import pytest
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from live_trading.core.reference_market_store import ReferenceMarketStore


def test_duplicate_keeps_first_receipt_and_revision_does_not_overwrite(tmp_path):
    store=ReferenceMarketStore(tmp_path/"market.sqlite3")
    args=("oi","BTC","2026-09-08T00:00:00+00:00")
    assert store.record(*args,"2026-09-08T00:00:01+00:00",{"quantity":100.})
    assert not store.record(*args,"2026-09-08T00:00:02+00:00",{"quantity":100.})
    with pytest.raises(RuntimeError,match="RECONCILIATION"):
        store.record(*args,"2026-09-08T00:00:03+00:00",{"quantity":101.})
    resumed=ReferenceMarketStore(store.path)
    rows=resumed.read("oi","BTC",since="2026-09-08T00:00:00+00:00")
    assert len(rows)==1
    assert rows[0]["first_received_at"]=="2026-09-08T00:00:01+00:00"
    assert rows[0]["payload"]["quantity"]==100.


def test_republished_closed_candle_preserves_first_envelope(tmp_path):
    store=ReferenceMarketStore(tmp_path/'market.sqlite3')
    args=('candle_1h','BTCUSDT','2026-09-08T00:00:00+00:00')
    first=dict(close=100.,exchange_event_time='2026-09-08T01:00:01Z')
    assert store.record(*args,'2026-09-08T01:00:02+00:00',first)
    repeated=dict(first,exchange_event_time='2026-09-08T01:00:03Z')
    assert not store.record(*args,'2026-09-08T01:00:04+00:00',repeated)
    with pytest.raises(RuntimeError,match='RECONCILIATION'):
        store.record(*args,'2026-09-08T01:00:05+00:00',dict(repeated,close=101.))
    rows=store.read('candle_1h','BTCUSDT',since=args[2])
    assert rows[0]['payload']==first
    assert rows[0]['first_received_at']=='2026-09-08T01:00:02+00:00'


def test_collector_recovery_duplicates_are_serialized(tmp_path,monkeypatch):
    store=ReferenceMarketStore(tmp_path/'market.sqlite3')
    trace=[]
    original=store.connect
    def traced():
        connection=original()
        connection.set_trace_callback(trace.append)
        return connection
    monkeypatch.setattr(store,'connect',traced)
    args=('funding','BTCUSDT','2026-09-09T00:00:00Z','2026-09-09T00:00:01Z',dict(rate=.001))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(lambda _:store.record(*args),range(32)))
    assert sum(results)==1
    # The duplicate check itself must be inside the write transaction.
    assert trace.index('BEGIN IMMEDIATE')<next(i for i,s in enumerate(trace) if s.startswith('SELECT payload'))
    assert len(store.read('funding','BTCUSDT',since=args[2]))==1


@pytest.mark.parametrize('kind',['market','outbox','runtime'])
def test_polling_connection_closes_at_context_exit(tmp_path,kind):
    from live_trading.core.reference_notifications import NotificationOutbox
    from live_trading.core.runtime_store import RuntimeStore
    if kind=='market': connect=ReferenceMarketStore(tmp_path/'market.sqlite3').connect
    elif kind=='outbox': connect=NotificationOutbox(tmp_path/'notifications.sqlite3').connect
    else: connect=RuntimeStore(tmp_path/'worker')._connect
    with connect() as db:
        db.execute('SELECT 1')
    with pytest.raises(sqlite3.ProgrammingError,match='closed'):
        db.execute('SELECT 1')
