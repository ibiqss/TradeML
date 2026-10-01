from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from live_trading.core.runtime_store import RuntimeStore


def expire(store):
    with sqlite3.connect(store.path) as db:
        db.execute('UPDATE runtime_locks SET heartbeat_at=?',
                   ((datetime.now(timezone.utc)-timedelta(minutes=10)).isoformat(),))


@pytest.mark.parametrize('method', ['event', 'state', 'checkpoint', 'health', 'transaction'])
def test_displaced_owner_cannot_write_any_state(tmp_path, method):
    old = RuntimeStore(tmp_path)
    old.acquire_owner()
    expire(old)
    new = RuntimeStore(tmp_path)
    new.acquire_owner()
    actions = {
        'event': lambda: old.append_event('entry', {}),
        'state': lambda: old.save_paper_state({'corrupt': True}),
        'checkpoint': lambda: old.set_checkpoint('BTC', last_processed_candle='future', expected_next_candle=None, status='OK'),
        'health': lambda: old.set_health('OK'),
    }
    with pytest.raises(RuntimeError, match='owner lease'):
        if method == 'transaction':
            with old.transaction():
                old.save_paper_state({'corrupt': True})
        else:
            actions[method]()
    assert new.load_paper_state() is None
    assert new.recent_events() == []
    assert new.list_checkpoints() == []
    assert new.get_health() is None
    new.save_paper_state({'correct': True})
    old.release_owner()
    new.heartbeat_owner()


def test_expiry_during_atomic_commit_rolls_back(tmp_path, monkeypatch):
    import live_trading.core.runtime_store as module
    store = RuntimeStore(tmp_path, owner_lease_seconds=30)
    store.acquire_owner()
    with pytest.raises(RuntimeError, match='owner lease'):
        with store.transaction():
            store.save_paper_state({'should_rollback': True})
            future = (datetime.now(timezone.utc)+timedelta(minutes=5)).isoformat()
            monkeypatch.setattr(module, '_now', lambda: future)
    assert store.load_paper_state() is None


def test_unleased_connection_cannot_write_owned_runtime(tmp_path):
    owner=RuntimeStore(tmp_path)
    owner.acquire_owner()
    impostor=RuntimeStore(tmp_path)
    with pytest.raises(RuntimeError,match='owner lease'):
        impostor.save_paper_state({'bad': True})
    assert owner.load_paper_state() is None


def test_caught_inner_error_cannot_commit_partial_candle(tmp_path):
    store=RuntimeStore(tmp_path)
    store.append_event('entry',{'v':1},event_id='id')
    with pytest.raises(RuntimeError,match='transaction aborted'):
        with store.transaction():
            store.save_paper_state({'partial':True})
            try:
                store.append_event('entry',{'v':2},event_id='id')
            except RuntimeError:
                pass
    assert store.load_paper_state() is None


@pytest.mark.parametrize('field,value', [
    ('symbol', 'ETH'), ('sleeve', 'other'), ('candidate_version', 'v2'),
    ('run_id', 'other'), ('lifecycle_key', 'other'),
    ('signal_candle_time', '2026-09-08T01:00:00Z'), ('event_time', '2026-09-08T02:00:00Z'),
])
def test_event_identity_conflicts_are_not_silent_retries(tmp_path, field, value):
    store = RuntimeStore(tmp_path)
    identity = dict(symbol='BTC', sleeve='long', candidate_version='v1', run_id='r',
                    lifecycle_key='key', signal_candle_time='2026-09-08T00:00:00Z',
                    event_time='2026-09-08T01:00:00Z')
    store.append_event('entry', {}, event_id='id', **identity)
    store.append_event('entry', {}, event_id='id', **identity)
    with pytest.raises(RuntimeError, match='EVENT_ID_CONFLICT'):
        store.append_event('entry', {}, event_id='id', **dict(identity, **{field: value}))
    assert len(store.recent_events()) == 1


def test_generated_ids_separate_symbol_and_version(tmp_path):
    store = RuntimeStore(tmp_path)
    for symbol, version in [('BTC', 'v1'), ('ETH', 'v1'), ('BTC', 'v2')]:
        store.append_event('entry', {}, symbol=symbol, candidate_version=version)
    assert len(store.recent_events()) == 3


def test_same_event_cannot_change_lifecycle_state(tmp_path):
    store = RuntimeStore(tmp_path)
    store.commit_lifecycle('key', 'OPEN', {}, event_type='change', event_id='id')
    with pytest.raises(RuntimeError, match='EVENT_ID_CONFLICT'):
        store.commit_lifecycle('key', 'CLOSED', {}, event_type='change', event_id='id')
    assert store.lifecycle_rows()[0]['state'] == 'OPEN'


def test_snapshot_identity_and_parity_conflicts_fail_closed(tmp_path):
    store = RuntimeStore(tmp_path)
    args = dict(snapshot_id='id', symbol='BTC', candle_time='t', input_hash='h', payload={})
    store.add_candle_input_snapshot(**args)
    with pytest.raises(RuntimeError, match='snapshot conflict'):
        store.add_candle_input_snapshot(**dict(args, symbol='ETH'))
    store.add_parity_snapshot(dict(parity_id='p', status='FAIL'))
    with pytest.raises(RuntimeError, match='parity snapshot conflict'):
        store.add_parity_snapshot(dict(parity_id='p', status='PASS'))
