"""Independent heartbeat watchdog; no strategy code or credentials required."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

STALE_AFTER_SECONDS = 30
# A worker that is being restarted can briefly publish a fresh heartbeat on
# every boot.  Recovery is only meaningful after the heartbeat has remained
# fresh for a full hysteresis window; otherwise every crash/restart cycle
# would be reported as a successful recovery.
RECOVERY_HYSTERESIS_SECONDS = 60


def inspect_worker(directory, outbox, *, now=None):
    clock = now or datetime.now(timezone.utc)
    if clock.tzinfo is None:
        raise ValueError('watchdog UTC clock required')
    root = Path(directory)
    try:
        status = json.loads((root / 'reference_worker_status.json').read_text(encoding='utf-8'))
        stamp = datetime.fromisoformat(status['updated_at'].replace('Z', '+00:00'))
        age = (clock - stamp).total_seconds()
        stale = not 0 <= age <= STALE_AFTER_SECONDS
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        stale = True
    # Persist the episode and its notification together in the outbox DB.
    # A notifier restart must neither forget recovery nor create a new alarm.
    with outbox.connect() as db:
        db.execute('CREATE TABLE IF NOT EXISTS watchdog_state(name TEXT PRIMARY KEY, stale INTEGER NOT NULL, episode TEXT NOT NULL)')
        columns={r[1] for r in db.execute('PRAGMA table_info(watchdog_state)')}
        if 'alerted' not in columns:
            db.execute('ALTER TABLE watchdog_state ADD COLUMN alerted INTEGER NOT NULL DEFAULT 1')
        if 'last_alert_at' not in columns:
            db.execute('ALTER TABLE watchdog_state ADD COLUMN last_alert_at REAL')
        if 'healthy_since' not in columns:
            db.execute('ALTER TABLE watchdog_state ADD COLUMN healthy_since REAL')
        db.execute('BEGIN IMMEDIATE')
        old = db.execute("SELECT stale,episode,alerted,last_alert_at,healthy_since FROM watchdog_state WHERE name='worker'").fetchone()
        previous = bool(old['stale']) if old else False
        episode = old['episode'] if old else ''
        alerted = bool(old['alerted']) if old else False
        try:
            last_alert_at = float(old['last_alert_at']) if old and old['last_alert_at'] is not None else None
        except (TypeError, ValueError, OverflowError):
            last_alert_at = None
        try:
            healthy_since = float(old['healthy_since']) if old and old['healthy_since'] is not None else None
        except (TypeError, ValueError, OverflowError):
            healthy_since = None
        transition = stale != previous
        if stale and transition:
            episode = hashlib.sha256(clock.isoformat().encode()).hexdigest()
            alerted = False
            healthy_since = None
        queued = False
        ts = clock.timestamp()
        # A persistent outage is still actionable after the normal 30-minute
        # suppression window. Recover the send time from the outbox when an
        # older watchdog_state row is upgraded so restart cannot disable this.
        if stale and alerted and not transition:
            if last_alert_at is None:
                latest = db.execute(
                    "SELECT MAX(created) FROM notification_outbox WHERE category='CRITICAL' AND body=?",
                    ('TradeBOTU: shadow worker heartbeat yok veya eski. Yeni girişler doğrulanamıyor; inceleme gerekli.',)
                ).fetchone()[0]
                try:
                    last_alert_at = float(latest) if latest is not None else None
                except (TypeError, ValueError, OverflowError):
                    last_alert_at = None
            if last_alert_at is None or ts-last_alert_at >= 1800:
                alerted = False
        # Do not emit recovery on the first fresh heartbeat after an outage.
        # Persist the start of the healthy interval so notifier restarts and
        # worker flapping cannot turn a short-lived heartbeat into a recovery.
        recovery_ready = False
        if not stale:
            if previous and healthy_since is None:
                healthy_since = ts
            recovery_ready = bool(
                previous is False
                and alerted
                and healthy_since is not None
                and ts - healthy_since >= RECOVERY_HYSTERESIS_SECONDS
            )
            # ``previous`` is false on the second healthy poll.  The flag is
            # intentionally evaluated from the durable state rather than the
            # in-memory notifier process, so a restart cannot lose the timer.
            if alerted and healthy_since is not None and ts - healthy_since >= RECOVERY_HYSTERESIS_SECONDS:
                recovery_ready = True
        if (stale and not alerted) or recovery_ready:
            category = 'CRITICAL' if stale else 'RECOVERY'
            body = ('TradeBOTU: shadow worker heartbeat yok veya eski. Yeni girişler doğrulanamıyor; inceleme gerekli.'
                    if stale else 'TradeBOTU: shadow worker heartbeat yeniden güncel. Veri/strateji readiness ayrı izleniyor.')
            identity = 'watchdog:' + episode + ':' + category
            if stale and last_alert_at is not None and ts-last_alert_at >= 1800:
                identity += ':' + str(int(ts//1800))
            queued = outbox.enqueue_in_transaction(db,identity,category,body,clock=ts)
            # A throttled/deduplicated enqueue is still an acknowledged
            # episode. Treat the existing matching row as delivered to this
            # state machine so it does not enqueue on every poll.
            acknowledged=queued or bool(db.execute(
                "SELECT 1 FROM notification_outbox WHERE category=? AND body=? LIMIT 1",
                (category,body)).fetchone())
            if stale:
                alerted = acknowledged
                if acknowledged:
                    last_alert_at = ts
            else:
                # One durable recovery closes the episode.  Keeping the
                # healthy timestamp is harmless, but clearing it makes the
                # one-shot semantics explicit and avoids re-emitting after a
                # notifier restart.
                if acknowledged:
                    alerted = False
                    healthy_since = None
        db.execute("INSERT OR REPLACE INTO watchdog_state(name,stale,episode,alerted,last_alert_at,healthy_since) VALUES('worker',?,?,?,?,?)", (int(stale), episode,int(alerted),last_alert_at,healthy_since))
    return dict(worker_heartbeat='STALE' if stale else 'CURRENT', transition=transition,notification_queued=queued)
