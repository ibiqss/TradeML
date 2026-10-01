import pytest
from live_trading.core.reference_notifications import NotificationOutbox, HealthAlerts


def test_delivery_and_restart_do_not_repeat(tmp_path):
    path=tmp_path/'notify.sqlite3'
    box=NotificationOutbox(path)
    assert box.enqueue('one','TEST','test',clock=1)
    calls=[]
    def transport(*args):
        calls.append(args)
        return dict(ok=True,result=dict(message_id=7))
    assert box.deliver_one('private','chat',transport=transport,clock=2)['status']=='DELIVERED'
    box=NotificationOutbox(path)
    assert not box.enqueue('one','TEST','test',clock=3)
    assert box.deliver_one('private','chat',transport=transport,clock=4) is None
    assert len(calls)==1
    assert b'private' not in path.read_bytes()


def test_uncertain_send_not_claimed_or_automatically_retried(tmp_path):
    box=NotificationOutbox(tmp_path/'notify.sqlite3')
    box.enqueue('one','ENTRY','paper only',clock=1)
    def timeout(*args): raise TimeoutError('secret should not be recorded')
    assert box.deliver_one('x','y',transport=timeout,clock=2)['status']=='UNKNOWN'
    assert box.deliver_one('x','y',transport=timeout,clock=3) is None


def test_throttle_and_error_suppression(tmp_path):
    box=NotificationOutbox(tmp_path/'notify.sqlite3')
    box.enqueue('one','CRITICAL','DATA_MISSING',clock=1)
    assert not box.enqueue('two','CRITICAL','DATA_MISSING',clock=2)
    reply=lambda *args:dict(ok=False,error_code=429,parameters=dict(retry_after=20))
    assert box.deliver_one('x','y',transport=reply,clock=3)['status']=='PENDING'
    assert box.deliver_one('x','y',transport=reply,clock=10) is None
    with pytest.raises(RuntimeError): box.enqueue('one','CRITICAL','different',clock=30)


def test_server_error_retries_with_bounded_backoff(tmp_path):
    box=NotificationOutbox(tmp_path/'notify.sqlite3')
    box.enqueue('one','ENTRY','paper only',clock=1)
    reply=lambda *args:dict(ok=False,error_code=503)
    assert box.deliver_one('x','y',transport=reply,clock=2)['status']=='PENDING'
    assert box.deliver_one('x','y',transport=reply,clock=5) is None


def test_interrupted_send_is_unknown(tmp_path):
    box=NotificationOutbox(tmp_path/'notify.sqlite3')
    box.enqueue('one','TEST','test')
    with box.connect() as db: db.execute("UPDATE notification_outbox SET status='SENDING'")
    box.recover_interrupted()
    with box.connect() as db: assert db.execute('SELECT status FROM notification_outbox').fetchone()[0]=='UNKNOWN'


def test_health_episode_throttles_reason_churn_and_recovers(tmp_path):
    box=NotificationOutbox(tmp_path/'notify.sqlite3')
    alerts=HealthAlerts(box)
    alerts.update({'CLOCK_SKEW'},clock=0)
    alerts.update({'CLOCK_SKEW'},clock=16)
    alerts.update({'CLOCK_SKEW','REST_STALE'},clock=40)
    with box.connect() as db:
        bodies=[row[0] for row in db.execute("SELECT body FROM notification_outbox ORDER BY created")]
    assert bodies==['TradeBOTU shadow: CLOCK_SKEW']
    alerts.update(set(),clock=41)
    alerts.update({'CLOCK_SKEW','REST_STALE'},clock=42)
    alerts.update({'CLOCK_SKEW','REST_STALE'},clock=58)
    with box.connect() as db:
        rows=db.execute("SELECT category,body FROM notification_outbox ORDER BY created").fetchall()
    assert [(row[0],row[1]) for row in rows]==[
        ('CRITICAL','TradeBOTU shadow: CLOCK_SKEW'),
        ('RECOVERY','TradeBOTU shadow: anlık veri/sağlık engeli kalktı. Kaçırılan saatler canlı değerlendirme sayılmaz; son değerlendirme durumunu dashboard gösterir.'),
    ]
