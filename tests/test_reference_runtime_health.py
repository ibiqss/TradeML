from datetime import datetime,timezone
from types import SimpleNamespace
import pytest
from live_trading.core.reference_runtime_health import evaluate


def test_missing_or_bad_health_blocks_entries(tmp_path):
    clock=datetime(2026,9,8,tzinfo=timezone.utc)
    values={k:dict(updated_at=clock.isoformat(),payload=dict(status='OK',offset_ms=0)) for k in ('collector','rest','clock')}
    values['collector']['payload']['status']='COLLECTING'
    values.update({k:dict(updated_at=clock.isoformat(),payload=dict(
        status='CONNECTED',last_message_at=clock.isoformat())) for k in ('socket:market','socket:public')})
    store=SimpleNamespace(status=values.get)
    assert evaluate(store,tmp_path,now=clock,disk_free=6*1024**3)['allow_new_entries']
    values['gap:BTCUSDT']=dict(payload=dict(status='REPAIRING'))
    assert not evaluate(store,tmp_path,now=clock,disk_free=6*1024**3)['allow_new_entries']
    values.pop('gap:BTCUSDT')
    values['clock']['payload']['offset_ms']=4000
    result=evaluate(store,tmp_path,now=clock,disk_free=1024**3)
    assert set(result['blockers'])=={'CLOCK_SKEW','DISK_CRITICAL'}
    assert not result['existing_positions_must_be_reconciled']


@pytest.mark.parametrize('key,value,expected', [
    ('clock', dict(offset_ms=float('nan')), 'CLOCK_SKEW'),
    ('clock', dict(offset_ms='broken'), 'CLOCK_SKEW'),
    ('clock', dict(offset_ms=None), 'CLOCK_SKEW'),
    ('collector', dict(status='FAILED'), 'COLLECTOR_NOT_READY'),
    ('socket:market', dict(status='RECONNECTING'), 'SOCKET_MARKET_NOT_READY'),
    ('socket:public', dict(status='RECONNECTING'), 'SOCKET_PUBLIC_NOT_READY'),
])
def test_invalid_health_cannot_admit_entries(tmp_path, key, value, expected):
    clock=datetime(2026,9,8,tzinfo=timezone.utc)
    values={k:dict(updated_at=clock.isoformat(),payload=dict(status='OK',offset_ms=0)) for k in ('collector','rest','clock')}
    values['collector']['payload']['status']='COLLECTING'
    values.update({k:dict(updated_at=clock.isoformat(),payload=dict(
        status='CONNECTED',last_message_at=clock.isoformat())) for k in ('socket:market','socket:public')})
    values[key]['payload']=value
    result=evaluate(SimpleNamespace(status=values.get),tmp_path,now=clock,disk_free=6*1024**3)
    assert not result['allow_new_entries']
    assert expected in result['blockers']
    assert not result['existing_positions_must_be_reconciled']


@pytest.mark.parametrize('stamp', [None, '', 'garbage', '2026-09-08T00:00:00', float('nan')])
def test_invalid_health_timestamp_is_visible_block_not_worker_crash(tmp_path, stamp):
    item=dict(updated_at=stamp,payload=dict(status='OK',offset_ms=0))
    result=evaluate(SimpleNamespace(status=lambda key:item),tmp_path,
                    now=datetime(2026,9,8,tzinfo=timezone.utc),disk_free=6*1024**3)
    assert not result['allow_new_entries']
    assert 'CLOCK_INVALID' in result['blockers']


def test_connected_socket_without_recent_message_is_not_ready(tmp_path):
    clock=datetime(2026,9,8,tzinfo=timezone.utc)
    values={k:dict(updated_at=clock.isoformat(),payload=dict(status='OK',offset_ms=0))
            for k in ('collector','rest','clock')}
    values['collector']['payload']['status']='COLLECTING'
    values['socket:market']=dict(updated_at=clock.isoformat(),payload=dict(
        status='CONNECTED',last_message_at='2026-09-07T23:59:00+00:00'))
    values['socket:public']=dict(updated_at=clock.isoformat(),payload=dict(
        status='CONNECTED',last_message_at=clock.isoformat()))
    result=evaluate(SimpleNamespace(status=values.get),tmp_path,now=clock,disk_free=6*1024**3)
    assert not result['allow_new_entries']
    assert 'SOCKET_MARKET_STALE' in result['blockers']
    assert result['source_health']['socket:market']['heartbeat_age_seconds']>10


def test_required_oi_boundary_names_only_missing_symbols(tmp_path):
    clock=datetime(2026,9,8,9,0,30,tzinfo=timezone.utc)
    values={k:dict(updated_at=clock.isoformat(),payload=dict(status='OK',offset_ms=0))
            for k in ('collector','rest','clock')}
    values['collector']['payload']['status']='COLLECTING'
    values.update({k:dict(updated_at=clock.isoformat(),payload=dict(
        status='CONNECTED',last_message_at=clock.isoformat()))
                   for k in ('socket:market','socket:public')})
    boundary='2026-09-08T09:00:00+00:00'
    for symbol in ('BTCUSDT','SOLUSDT'):
        values['oi_poll:'+symbol]=dict(updated_at=clock.isoformat(),payload=dict(
            status='OK',expected_boundary=boundary,latest_event_time=boundary,
            boundary_present=True))
    values['oi_poll:ETHUSDT']=dict(updated_at=clock.isoformat(),payload=dict(
        status='OK',expected_boundary='2026-09-08T08:55:00+00:00',
        latest_event_time='2026-09-08T08:55:00+00:00',boundary_present=False))
    result=evaluate(SimpleNamespace(status=values.get),tmp_path,now=clock,
                    disk_free=6*1024**3,required_oi_boundary=boundary)
    assert not result['allow_new_entries']
    assert 'OI_BOUNDARY_MISSING:ETHUSDT' in result['blockers']
    assert 'OI_BOUNDARY_MISSING:BTCUSDT' not in result['blockers']
    assert result['source_health']['oi_boundary']['by_symbol']['SOLUSDT']['boundary_present']


def test_delayed_oi_poll_can_attest_requested_boundary_from_response_window(tmp_path):
    clock=datetime(2026,9,8,9,5,30,tzinfo=timezone.utc)
    values={k:dict(updated_at=clock.isoformat(),payload=dict(status='OK',offset_ms=0))
            for k in ('collector','rest','clock')}
    values['collector']['payload']['status']='COLLECTING'
    values.update({k:dict(updated_at=clock.isoformat(),payload=dict(
        status='CONNECTED',last_message_at=clock.isoformat()))
                   for k in ('socket:market','socket:public')})
    boundary='2026-09-08T09:00:00+00:00'
    for symbol in ('BTCUSDT','ETHUSDT','SOLUSDT'):
        values['oi_poll:'+symbol]=dict(updated_at=clock.isoformat(),payload=dict(
            status='OK',expected_boundary='2026-09-08T09:05:00+00:00',
            latest_event_time='2026-09-08T09:05:00+00:00',boundary_present=True,
            available_event_times=['2026-09-08T09:00:00+00:00',
                                   '2026-09-08T09:05:00+00:00']))
    result=evaluate(SimpleNamespace(status=values.get),tmp_path,now=clock,
                    disk_free=6*1024**3,required_oi_boundary=boundary)
    assert result['allow_new_entries']
    assert result['source_health']['oi_boundary']['by_symbol']['BTCUSDT']['boundary_present']


def test_causal_live_oi_snapshot_admits_boundary_without_delayed_hist_row(tmp_path):
    clock=datetime(2026,9,8,9,0,30,tzinfo=timezone.utc)
    values={k:dict(updated_at=clock.isoformat(),payload=dict(status='OK',offset_ms=0))
            for k in ('collector','rest','clock')}
    values['collector']['payload']['status']='COLLECTING'
    values.update({k:dict(updated_at=clock.isoformat(),payload=dict(
        status='CONNECTED',last_message_at=clock.isoformat()))
                   for k in ('socket:market','socket:public')})
    rows=[]
    for symbol in ('BTCUSDT','ETHUSDT','SOLUSDT'):
        rows.append(dict(symbol=symbol,event_time='2026-09-08T08:59:45+00:00',
                         first_received_at='2026-09-08T09:00:04+00:00'))
    class Store:
        def status(self,key): return values.get(key)
        def read(self,kind,symbol,**kwargs):
            return [row for row in rows if row['symbol']==symbol] if kind=='oi_live' else []
    result=evaluate(Store(),tmp_path,now=clock,disk_free=6*1024**3,
                    required_oi_boundary='2026-09-08T09:00:00+00:00')
    assert result['allow_new_entries']
    assert all(item['source']=='oi_live_asof'
               for item in result['source_health']['oi_boundary']['by_symbol'].values())


def test_causal_live_oi_snapshot_that_is_too_old_blocks_boundary(tmp_path):
    clock=datetime(2026,9,8,9,0,30,tzinfo=timezone.utc)
    values={k:dict(updated_at=clock.isoformat(),payload=dict(status='OK',offset_ms=0))
            for k in ('collector','rest','clock')}
    values['collector']['payload']['status']='COLLECTING'
    values.update({k:dict(updated_at=clock.isoformat(),payload=dict(
        status='CONNECTED',last_message_at=clock.isoformat()))
                   for k in ('socket:market','socket:public')})
    rows=[]
    for symbol in ('BTCUSDT','ETHUSDT','SOLUSDT'):
        rows.append(dict(symbol=symbol,event_time='2026-09-08T08:30:00+00:00',
                         first_received_at='2026-09-08T09:00:04+00:00'))
    class Store:
        def status(self,key): return values.get(key)
        def read(self,kind,symbol,**kwargs):
            return [row for row in rows if row['symbol']==symbol] if kind=='oi_live' else []
    result=evaluate(Store(),tmp_path,now=clock,disk_free=6*1024**3,
                    required_oi_boundary='2026-09-08T09:00:00+00:00')
    assert not result['allow_new_entries']
    assert all('OI_BOUNDARY_STALE:'+symbol in result['blockers']
               for symbol in ('BTCUSDT','ETHUSDT','SOLUSDT'))
    assert result['source_health']['oi_boundary']['by_symbol']['BTCUSDT']['status']=='STALE'


def test_stale_live_oi_falls_back_to_fresh_historical_boundary(tmp_path):
    clock=datetime(2026,9,8,9,0,30,tzinfo=timezone.utc)
    values={k:dict(updated_at=clock.isoformat(),payload=dict(status='OK',offset_ms=0))
            for k in ('collector','rest','clock')}
    values['collector']['payload']['status']='COLLECTING'
    values.update({k:dict(updated_at=clock.isoformat(),payload=dict(
        status='CONNECTED',last_message_at=clock.isoformat()))
                   for k in ('socket:market','socket:public')})
    boundary='2026-09-08T09:00:00+00:00'
    for symbol in ('BTCUSDT','ETHUSDT','SOLUSDT'):
        values['oi_poll:'+symbol]=dict(updated_at=clock.isoformat(),payload=dict(
            status='OK',expected_boundary=boundary,latest_event_time=boundary,
            boundary_present=True))
    rows=[dict(event_time='2026-09-08T08:30:00+00:00',
               first_received_at='2026-09-08T09:00:04+00:00')]
    class Store:
        def status(self,key): return values.get(key)
        def read(self,kind,symbol,**kwargs): return rows if kind=='oi_live' else []
    result=evaluate(Store(),tmp_path,now=clock,disk_free=6*1024**3,
                    required_oi_boundary=boundary)
    assert result['allow_new_entries']
    assert all(item['status']=='OK' for item in result['source_health']['oi_boundary']['by_symbol'].values())


def test_missing_gap_evidence_is_visible_without_false_repair_alarm(tmp_path):
    clock=datetime(2026,9,8,tzinfo=timezone.utc)
    values={k:dict(updated_at=clock.isoformat(),payload=dict(status='OK',offset_ms=0))
            for k in ('collector','rest','clock')}
    values['collector']['payload']['status']='COLLECTING'
    values.update({k:dict(updated_at=clock.isoformat(),payload=dict(
        status='CONNECTED',last_message_at=clock.isoformat()))
                   for k in ('socket:market','socket:public')})
    result=evaluate(SimpleNamespace(status=values.get),tmp_path,now=clock,disk_free=6*1024**3)
    assert result['allow_new_entries']
    assert result['source_health']['gap:BTCUSDT']['status']=='NO_EVIDENCE'
