"""Retention limited to this collector's SQLite evidence, not files/releases.

Without a trustworthy worker recovery floor, nothing is deleted. Trade/event
ledgers, aggregate cursors and checkpoints are never retention targets.
"""
from datetime import datetime,timedelta,timezone


def prune_market(store,*,recovery_floor,now=None):
    if recovery_floor is None:
        return dict(status='SKIPPED_NO_RECOVERY_FLOOR',deleted=0)
    clock=now or datetime.now(timezone.utc)
    floor=datetime.fromisoformat(str(recovery_floor).replace('Z','+00:00'))
    if clock.tzinfo is None or floor.tzinfo is None or floor>clock:
        raise ValueError('invalid retention recovery floor')
    counts={}
    with store.connect() as db:
        for kind,days in [('oi_poll',7),('candle_5m',30),('candle_1h',90),('flow_1h',90),('oi',90),('oi_live',2),('funding',90),('recovered_hour',90)]:
            cutoff=min(clock-timedelta(days=days),floor).astimezone(timezone.utc).isoformat()
            cursor=db.execute('DELETE FROM market_evidence WHERE kind=? AND event_time<?',(kind,cutoff))
            counts[kind]=cursor.rowcount
    # WAL checkpoint does not rewrite another process's state or run VACUUM.
    with store.connect() as db: db.execute('PRAGMA wal_checkpoint(PASSIVE)')
    return dict(status='BOUNDED_RETENTION',deleted=sum(counts.values()),by_kind=counts)
