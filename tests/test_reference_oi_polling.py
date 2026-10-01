import asyncio
from datetime import datetime,timezone
import time
from types import SimpleNamespace

import pytest

from live_trading.core import reference_collector as module
from live_trading.core.reference_collector import ReferenceCollector,PublicREST,oi_poll_delay
from live_trading.core.reference_notifications import HealthAlerts,NotificationOutbox
from live_trading.core.reference_live_sources import SourceCompletionPending,synchronous_hour
from tests.test_reference_live_sources import seeded


def test_slow_http_response_does_not_serialize_other_coin(monkeypatch):
    async def scenario():
        first=asyncio.Event();release=asyncio.Event();calls=[]
        async def transport(fn):
            calls.append(fn)
            if len(calls)==1:
                first.set()
                await release.wait()
            return []
        monkeypatch.setattr(module.asyncio,'to_thread',transport)
        rest=PublicREST()
        slow=asyncio.create_task(rest.get('/futures/data/openInterestHist',symbol='BTCUSDT'))
        try:
            await first.wait()
            assert await asyncio.wait_for(rest.get('/futures/data/openInterestHist',symbol='SOLUSDT'),1)==[]
            assert not slow.done()
        finally:
            release.set()
            await slow
    asyncio.run(scenario())


def test_all_lanes_share_pacing_and_cooldown():
    async def scenario():
        rest=PublicREST()
        rest.cooldown_until=time.monotonic()+.04
        point=time.monotonic()
        await rest.admit()
        assert time.monotonic()-point>=.035
        point=time.monotonic()
        await rest.admit()
        assert time.monotonic()-point>=.24
    asyncio.run(scenario())


def test_throttled_lane_sets_shared_cooldown(monkeypatch):
    async def scenario():
        async def transport(fn):
            raise module.urllib.error.HTTPError('redacted',429,'limited',{'Retry-After':'10'},None)
        monkeypatch.setattr(module.asyncio,'to_thread',transport)
        rest=PublicREST()
        pending=asyncio.create_task(rest.get('/fapi/v1/time'))
        try:
            for _ in range(30):
                if rest.cooldown_until>time.monotonic(): break
                await asyncio.sleep(.005)
            assert rest.cooldown_until-time.monotonic()>9
            assert not rest.lock.locked()
        finally:
            pending.cancel()
            await asyncio.gather(pending,return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize('stamp,latest,expected',[
    ('2026-09-10T00:00:00+00:00',None,5),
    ('2026-09-10T00:00:45+00:00',None,5),
    ('2026-09-10T00:01:35+00:00',None,5),
    ('2026-09-10T00:00:45+00:00','2026-09-10T00:00:00+00:00',30),
    ('2026-09-10T00:04:58+00:00',None,2),
    ('2026-09-10T00:05:00+00:00',None,5),
])
def test_boundary_poll_cadence(stamp,latest,expected):
    assert oi_poll_delay(datetime.fromisoformat(stamp),latest)==expected


def test_funding_and_btc_delay_cannot_hold_eth_sol_or_clock(tmp_path):
    async def scenario():
        collector=ReferenceCollector(tmp_path)
        stalled=asyncio.Event();done=set();ready=asyncio.Event()
        async def oi(symbol):
            if symbol=='BTCUSDT': await stalled.wait()
            done.add(symbol)
            if {'SOLUSDT','ETHUSDT','clock'}<=done: ready.set()
            return module.now()
        async def funding(symbol): await stalled.wait()
        async def clock():
            done.add('clock')
            if {'SOLUSDT','ETHUSDT','clock'}<=done: ready.set()
        collector.poll_oi=oi;collector.poll_oi_live=oi;collector.poll_funding=funding;collector.poll_clock=clock
        task=asyncio.create_task(collector.snapshots())
        try:
            await asyncio.wait_for(ready.wait(),1)
            assert 'BTCUSDT' not in done
        finally:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
    asyncio.run(scenario())


def test_oi_first_receipt_and_boundary_evidence_are_preserved(tmp_path,monkeypatch):
    collector=ReferenceCollector(tmp_path)
    stamp='2026-09-10T00:00:05+00:00'
    monkeypatch.setattr(module,'now',lambda:stamp)
    class Rest:
        async def get(self,path,**params):
            assert path=='/futures/data/openInterestHist' and params['period']=='5m'
            return [dict(timestamp=1788998400000,sumOpenInterest='10',sumOpenInterestValue='1000')]
    # Compute the fixture timestamp, never rely on hand-entered epoch math.
    class CorrectRest(Rest):
        async def get(self,*args,**kwargs):
            rows=await super().get(*args,**kwargs)
            rows[0]['timestamp']=int(datetime(2026,9,10,tzinfo=timezone.utc).timestamp()*1000)
            return rows
    collector.rest=CorrectRest()
    asyncio.run(collector.poll_oi('SOLUSDT'))
    stamp='2026-09-10T00:00:12+00:00'
    asyncio.run(collector.poll_oi('SOLUSDT'))
    rows=collector.store.read('oi','SOLUSDT',since='2026-09-10')
    assert len(rows)==1 and rows[0]['first_received_at'].endswith('00:00:05+00:00')
    assert rows[0]['payload']['unit']=='BASE_QUANTITY'
    polls=collector.store.read('oi_poll','SOLUSDT',since='2026-09-10')
    assert len(polls)==2 and all(r['payload']['boundary_present'] for r in polls)


def test_live_oi_snapshot_is_recorded_separately(tmp_path):
    collector=ReferenceCollector(tmp_path)
    class Rest:
        async def get(self,path,**params):
            assert path=='/fapi/v1/openInterest' and params['symbol']=='BTCUSDT'
            return dict(symbol='BTCUSDT',openInterest='12.5',time=1788998405000)
    collector.rest=Rest()
    asyncio.run(collector.poll_oi_live('BTCUSDT'))
    rows=collector.store.read('oi_live','BTCUSDT',since='2026-09-10')
    assert len(rows)==1 and rows[0]['payload']['open_interest']==12.5
    assert collector.store.status('oi_live_poll:BTCUSDT')['payload']['status']=='OK'


def test_failed_one_lane_does_not_fake_healthy_rest(tmp_path):
    collector=ReferenceCollector(tmp_path)
    stamp=module.now()
    for kind in ('oi','funding'):
        for symbol in module.SYMBOLS:
            collector.store.health(kind+'_poll:'+symbol,stamp,dict(status='OK'))
    collector.snapshot_health()
    assert collector.store.status('rest')['payload']['status']=='OK'
    collector.store.health('oi_poll:SOLUSDT',stamp,dict(status='WAITING_DATA'))
    collector.snapshot_health()
    assert collector.store.status('rest')['payload']['pending_sources']==['oi_poll:SOLUSDT']


def test_live_oi_lane_can_cover_delayed_historical_poll(tmp_path):
    collector=ReferenceCollector(tmp_path)
    stamp=module.now()
    for symbol in module.SYMBOLS:
        collector.store.health('oi_poll:'+symbol,stamp,dict(status='WAITING_DATA'))
        collector.store.health('oi_live_poll:'+symbol,stamp,dict(status='OK'))
        collector.store.health('funding_poll:'+symbol,stamp,dict(status='OK'))
    collector.snapshot_health()
    assert collector.store.status('rest')['payload']['status']=='OK'


def test_all_missing_oi_peers_named_without_partial_or_future_use(tmp_path):
    store=seeded(tmp_path)
    with store.connect() as db:
        db.execute("UPDATE market_evidence SET first_received_at='2026-09-08T09:01:31+00:00' WHERE kind='oi'")
    with pytest.raises(SourceCompletionPending) as failure:
        synchronous_hour(store,bar_open='2026-09-08T08:00Z',now='2026-09-08T09:00:59Z')
    assert {d['symbol'] for d in failure.value.diagnostics}==set(module.SYMBOLS)
    assert {d['code'] for d in failure.value.diagnostics}=={'EXACT_OI_BOUNDARY_UNAVAILABLE'}
    with pytest.raises(RuntimeError,match='outside realtime'):
        synchronous_hour(store,bar_open='2026-09-08T08:00Z',now='2026-09-08T09:06:01Z')


def test_completion_wait_and_brief_stale_do_not_spam(tmp_path):
    box=NotificationOutbox(tmp_path/'alerts.sqlite3');alerts=HealthAlerts(box)
    alerts.update(['SOURCE_COMPLETION_PENDING'],clock=1)
    alerts.update(['COLLECTOR_STALE'],clock=2)
    alerts.update([],clock=3)
    with box.connect() as db: assert db.execute('SELECT count(*) FROM notification_outbox').fetchone()[0]==0


def test_recovery_transition_is_one_alert_not_three_and_not_live_success(tmp_path):
    box=NotificationOutbox(tmp_path/'alerts.sqlite3');alerts=HealthAlerts(box)
    alerts.update(['MISSING_CLOSED_HOURS_REQUIRE_RECOVERY'],clock=61)
    alerts.update(['MISSING_CLOSED_HOURS_REQUIRE_RECOVERY','RECOVERY_RECONCILIATION_PENDING'],clock=62)
    alerts.update(['RECOVERY_RECONCILIATION_PENDING'],clock=63)
    alerts.update([],clock=64)
    with box.connect() as db:
        rows=db.execute('SELECT category,body FROM notification_outbox ORDER BY created').fetchall()
    assert [r['category'] for r in rows]==['CRITICAL','RECOVERY']
    assert 'HOURLY_EVALUATION_MISSED' in rows[0]['body']
    assert 'canlı değerlendirme sayılmaz' in rows[1]['body']


def test_stale_sustained_is_still_alerted(tmp_path):
    box=NotificationOutbox(tmp_path/'alerts.sqlite3');alerts=HealthAlerts(box)
    alerts.update(['CLOCK_STALE'],clock=1)
    alerts.update(['CLOCK_STALE'],clock=17)
    with box.connect() as db:
        assert db.execute("SELECT count(*) FROM notification_outbox WHERE category='CRITICAL'").fetchone()[0]==1
