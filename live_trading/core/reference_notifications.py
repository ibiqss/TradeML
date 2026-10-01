"""Durable Telegram outbox, with explicit uncertain-delivery semantics.

Telegram has no client idempotency key. A crash/timeout after transmission is
UNKNOWN, never falsely delivered and never automatically resent as a duplicate.
Tokens and server error bodies are not stored or reported.
"""
import json
import sqlite3
import time
import urllib.request
import urllib.error
from pathlib import Path
from .sqlite_connection import ClosingConnection


class NotificationOutbox:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS notification_outbox(
                id TEXT PRIMARY KEY, category TEXT NOT NULL, body TEXT NOT NULL,
                status TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL,
                message_id INTEGER, retry_at REAL NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0)''')
            columns={row[1] for row in db.execute('PRAGMA table_info(notification_outbox)')}
            if 'attempts' not in columns:
                db.execute('ALTER TABLE notification_outbox ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0')

    def connect(self):
        db=sqlite3.connect(self.path,timeout=10,factory=ClosingConnection)
        db.row_factory=sqlite3.Row
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        return db

    def enqueue(self,event_id,category,text,*,clock=None):
        now=time.time() if clock is None else clock
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            return self.enqueue_in_transaction(db,event_id,category,text,clock=now)

    def enqueue_in_transaction(self,db,event_id,category,text,*,clock):
        """Use the same validation/throttle in atomic watchdog transitions."""
        if not db.in_transaction: raise RuntimeError('notification transaction required')
        if category not in {'TEST','STARTUP','ENTRY','EXIT','CRITICAL','RECOVERY','DAILY'}:
            raise ValueError('notification category not permitted')
        if not isinstance(text,str) or not text or len(text)>3500:
            raise ValueError('invalid notification text')
        now=clock
        row=db.execute('SELECT category,body FROM notification_outbox WHERE id=?',(event_id,)).fetchone()
        if row:
            if (row['category'],row['body'])!=(category,text):
                raise RuntimeError('NOTIFICATION_ID_CONFLICT')
            return False
        if category=='CRITICAL':
            recent=db.execute("SELECT 1 FROM notification_outbox WHERE category='CRITICAL' AND body=? AND created>?",(text,now-1800)).fetchone()
            if recent: return False
        db.execute('INSERT INTO notification_outbox(id,category,body,status,created,updated) VALUES(?,?,?,?,?,?)',
            (event_id,category,text,'PENDING',now,now))
        return True

    def recover_interrupted(self):
        # Only after acquiring the notifier's exclusive runtime owner lease.
        with self.connect() as db:
            db.execute("UPDATE notification_outbox SET status='UNKNOWN',updated=? WHERE status='SENDING'",(time.time(),))

    def contains(self,event_id):
        with self.connect() as db:
            return db.execute('SELECT 1 FROM notification_outbox WHERE id=?',(event_id,)).fetchone() is not None

    def deliver_one(self,token,chat_id,*,transport=None,clock=None):
        now=time.time() if clock is None else clock
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute("SELECT * FROM notification_outbox WHERE status='PENDING' AND retry_at<=? ORDER BY created,id LIMIT 1",(now,)).fetchone()
            if row is None: return None
            db.execute("UPDATE notification_outbox SET status='SENDING',updated=? WHERE id=?",(now,row['id']))
        try:
            result=(transport or send)(token,chat_id,row['body'])
            if result.get('ok') is True and isinstance(result.get('result',{}).get('message_id'),int):
                status,message_id,retry='DELIVERED',result['result']['message_id'],0
            elif result.get('error_code')==429:
                status,message_id,retry='PENDING',None,now+max(1,min(3600,float(result.get('parameters',{}).get('retry_after',60))))
            elif result.get('error_code') in {500,502,503,504}:
                # A server-side rejection is known not to be a delivered
                # message, so it is safe to retry with a bounded backoff.
                attempts=int(row['attempts'] or 0)+1
                if attempts<=5:
                    status,message_id,retry='PENDING',None,now+min(900,2**attempts*5)
                else:
                    status,message_id,retry='FAILED',None,0
            else:
                status,message_id,retry='FAILED',None,0
        except Exception:
            status,message_id,retry='UNKNOWN',None,0
        with self.connect() as db:
            attempts=int(row['attempts'] or 0)
            if status=='PENDING': attempts+=1
            db.execute('UPDATE notification_outbox SET status=?,updated=?,message_id=?,retry_at=?,attempts=? WHERE id=?',
                (status,now,message_id,retry,attempts,row['id']))
        return dict(id=row['id'],status=status,message_id=message_id)


class HealthAlerts:
    """Debounce alert delivery only; the execution safety gates never wait."""
    def __init__(self,outbox):
        self.outbox=outbox
        self.since=None
        self.announced=False
        self.last_sent=None
        self.active_key=None
        self.last_sent_by_key={}

    def update(self,reasons,*,clock):
        reasons=set(reasons)-{'SOURCE_COMPLETION_PENDING'}
        missed=bool(reasons & {'MISSING_CLOSED_HOURS_REQUIRE_RECOVERY','RECOVERY_RECONCILIATION_PENDING'})
        if missed:
            reasons-={'MISSING_CLOSED_HOURS_REQUIRE_RECOVERY','RECOVERY_RECONCILIATION_PENDING'}
            reasons.add('HOURLY_EVALUATION_MISSED_RECOVERY_ONLY')
        if not reasons:
            if self.announced:
                self.outbox.enqueue('health-recovery:'+str(clock),'RECOVERY',
                    'TradeBOTU shadow: anlık veri/sağlık engeli kalktı. Kaçırılan saatler canlı değerlendirme sayılmaz; son değerlendirme durumunu dashboard gösterir.',clock=clock)
            self.since=None
            self.announced=False
            self.last_sent=None
            self.active_key=None
            return
        # During one health episode the blocker set naturally changes while
        # sources reconnect or a historical hour is repaired (flow gaps,
        # socket freshness, REST readiness, etc.).  Those transient
        # combinations are one outage, not a stream of independent Telegram
        # incidents.  Keep a stable key for every non-empty episode so the
        # existing 30-minute critical throttle applies consistently.  The
        # normalized reason text still records the latest blocker set in the
        # first notification; only the deduplication identity is stable.
        key=('__HEALTH_EPISODE__',)
        if self.since is None:
            self.since=clock
            self.active_key=key
        # The 15 second stability window applies only to the first appearance
        # of a health set.  A newly added failure must not be hidden behind a
        # different failure's 30 minute cooldown.
        if not missed and key==self.active_key and clock-self.since<15: return
        last=self.last_sent_by_key.get(key)
        if last is not None and clock-last<1800: return
        sent=self.outbox.enqueue('health-critical:'+str(clock),'CRITICAL',
            'TradeBOTU shadow: '+','.join(sorted(reasons)),clock=clock)
        # ``False`` means an identical episode already exists (same event id
        # or the 30-minute critical throttle), not that this episode is
        # unacknowledged.  Mark it acknowledged so a harmless duplicate does
        # not retry forever or suppress the eventual recovery transition.
        self.announced=True
        self.last_sent=clock
        self.active_key=key
        self.last_sent_by_key[key]=clock


def send(token,chat_id,text):
    # Secret URL never appears in a raised exception or returned diagnostic.
    request=urllib.request.Request('https://api.telegram.org/bot'+token+'/sendMessage',
        data=json.dumps(dict(chat_id=chat_id,text=text)).encode(),headers={'Content-Type':'application/json'},method='POST')
    try:
        with urllib.request.urlopen(request,timeout=15) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code==429:
            return json.load(error)
        return dict(ok=False,error_code=error.code)
