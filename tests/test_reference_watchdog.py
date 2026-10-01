import json
from datetime import datetime, timezone, timedelta
from live_trading.core.reference_notifications import NotificationOutbox
from live_trading.core.reference_watchdog import inspect_worker


def test_missing_stale_restart_and_recovery_are_durable(tmp_path):
    clock = datetime(2026, 9, 9, tzinfo=timezone.utc)
    box = NotificationOutbox(tmp_path/'notify.sqlite3')
    assert inspect_worker(tmp_path, box, now=clock)['transition']
    box = NotificationOutbox(box.path)
    assert not inspect_worker(tmp_path, box, now=clock+timedelta(minutes=5))['transition']
    (tmp_path/'reference_worker_status.json').write_text(json.dumps(dict(updated_at=clock.isoformat())))
    assert inspect_worker(tmp_path, box, now=clock)['worker_heartbeat'] == 'CURRENT'
    assert not inspect_worker(tmp_path, box, now=clock)['transition']
    # A single fresh heartbeat is not a recovery: a restarting worker can
    # publish one before crashing again.  Recovery requires a durable healthy
    # interval, surviving notifier restarts.
    (tmp_path/'reference_worker_status.json').write_text(json.dumps(dict(updated_at=(clock+timedelta(seconds=59)).isoformat())))
    assert not inspect_worker(tmp_path, box, now=clock+timedelta(seconds=59))['notification_queued']
    (tmp_path/'reference_worker_status.json').write_text(json.dumps(dict(updated_at=(clock+timedelta(seconds=61)).isoformat())))
    assert inspect_worker(tmp_path, box, now=clock+timedelta(seconds=61))['notification_queued']
    with box.connect() as db:
        assert [r[0] for r in db.execute('SELECT category FROM notification_outbox ORDER BY rowid')] == ['CRITICAL','RECOVERY']


def test_future_heartbeat_does_not_hide_worker_failure(tmp_path):
    clock = datetime(2026, 9, 9, tzinfo=timezone.utc)
    (tmp_path/'reference_worker_status.json').write_text(json.dumps(dict(updated_at=(clock+timedelta(hours=1)).isoformat())))
    box = NotificationOutbox(tmp_path/'notify.sqlite3')
    assert inspect_worker(tmp_path, box, now=clock)['worker_heartbeat'] == 'STALE'


def test_flapping_alarm_throttles_but_persistent_outage_retries_after_window(tmp_path):
    clock=datetime(2026,9,9,tzinfo=timezone.utc)
    box=NotificationOutbox(tmp_path/'notify.sqlite3')
    path=tmp_path/'reference_worker_status.json'
    inspect_worker(tmp_path,box,now=clock)
    path.write_text(json.dumps(dict(updated_at=clock.isoformat())))
    inspect_worker(tmp_path,box,now=clock)
    assert not inspect_worker(tmp_path,box,now=clock+timedelta(seconds=30))['notification_queued']
    with box.connect() as db:
        assert db.execute('SELECT COUNT(*) FROM notification_outbox').fetchone()[0]==1
    # Suppression is durable, but must not hide an ongoing outage indefinitely.
    box=NotificationOutbox(box.path)
    assert inspect_worker(tmp_path,box,now=clock+timedelta(minutes=31))['notification_queued']
    assert not inspect_worker(tmp_path,box,now=clock+timedelta(minutes=32))['notification_queued']


def test_malformed_heartbeat_is_stale_without_crashing_notifier(tmp_path):
    (tmp_path/'reference_worker_status.json').write_text('{"updated_at": null}')
    box=NotificationOutbox(tmp_path/'notify.sqlite3')
    assert inspect_worker(tmp_path,box)['worker_heartbeat']=='STALE'
