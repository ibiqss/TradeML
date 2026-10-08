"""Compact durable public market evidence shared by collector and worker.

This store has no exchange credential or order API. Historical backfill and
first live receipt remain distinct; later publication never rewrites receipt.
"""
import json
import hashlib
from pathlib import Path
import sqlite3
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from .sqlite_connection import ClosingConnection


_SOURCE_INTERVALS={
    "candle_1h":timedelta(hours=1),
    "candle_5m":timedelta(minutes=5),
    "flow_1h":timedelta(hours=1),
}


def _parse_timestamp(value, field):
    if not isinstance(value,str):
        raise ValueError("SOURCE_"+field.upper()+"_TIMESTAMP_INVALID")
    try:
        parsed=datetime.fromisoformat(value.replace("Z","+00:00"))
    except (TypeError,ValueError):
        raise ValueError("SOURCE_"+field.upper()+"_TIMESTAMP_INVALID") from None
    if parsed.tzinfo is None:
        raise ValueError("SOURCE_"+field.upper()+"_TIMEZONE_REQUIRED")
    return parsed.astimezone(timezone.utc)


def _validate_source_payload(kind,symbol,event_time,received_at,payload):
    """Bind source envelope identity to its durable market-evidence key.

    Older generic store fixtures may omit source envelope fields, so identity
    checks are applied whenever those fields are present. Actual candle/flow
    records always carry bar boundaries and therefore also receive the
    completed-close receipt check here, before they can be persisted.
    """
    if not isinstance(payload,Mapping):
        raise ValueError("SOURCE_PAYLOAD_MAPPING_REQUIRED")
    interval=_SOURCE_INTERVALS.get(kind)
    if interval is None:
        return
    for field in ("symbol","s"):
        if field in payload and payload[field]!=symbol:
            raise ValueError("SOURCE_SYMBOL_MISMATCH")
    expected_interval={"candle_1h":"1h","candle_5m":"5m","flow_1h":"1h"}[kind]
    for field in ("interval","i"):
        if field in payload and payload[field]!=expected_interval:
            raise ValueError("SOURCE_INTERVAL_MISMATCH")
    has_open="bar_open" in payload
    has_close="bar_close" in payload
    if not has_open and not has_close:
        return
    opened=_parse_timestamp(event_time,"event_time")
    if has_open and _parse_timestamp(payload["bar_open"],"bar_open")!=opened:
        raise ValueError("SOURCE_BAR_OPEN_MISMATCH")
    closed=opened+interval
    if has_close and _parse_timestamp(payload["bar_close"],"bar_close")!=closed:
        raise ValueError("SOURCE_BAR_CLOSE_MISMATCH")
    if has_close and _parse_timestamp(received_at,"received_at")<closed:
        raise ValueError("SOURCE_PRE_CLOSE_RECEIPT")


class ReferenceMarketStore:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as connection:
            connection.executescript('''
            CREATE TABLE IF NOT EXISTS market_evidence (
                kind TEXT NOT NULL, symbol TEXT NOT NULL, event_time TEXT NOT NULL,
                first_received_at TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(kind,symbol,event_time));
            CREATE TABLE IF NOT EXISTS collector_health (
                name TEXT PRIMARY KEY, updated_at TEXT NOT NULL, payload TEXT NOT NULL);
            ''')

    def connect(self):
        connection=sqlite3.connect(self.path,timeout=10,factory=ClosingConnection)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def record(self,kind,symbol,event_time,received_at,payload):
        _validate_source_payload(kind,symbol,event_time,received_at,payload)
        encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False)
        with self.connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            old=connection.execute("SELECT payload FROM market_evidence WHERE kind=? AND symbol=? AND event_time=?",
                                   (kind,symbol,event_time)).fetchone()
            if old:
                if old[0]!=encoded:
                    # A repeated final candle can be re-published with a new
                    # exchange envelope timestamp. Keep the first envelope
                    # and receipt; only content changes require reconciliation.
                    before,after=json.loads(old[0]),dict(payload)
                    if kind in {"candle_1h","candle_5m"}:
                        before.pop("exchange_event_time",None)
                        after.pop("exchange_event_time",None)
                    if before!=after:
                        raise RuntimeError("SOURCE_REVISION_REQUIRES_RECONCILIATION")
                return False
            connection.execute("INSERT INTO market_evidence VALUES (?,?,?,?,?)",(kind,symbol,event_time,received_at,encoded))
        return True

    def health(self,name,received_at,payload):
        encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False)
        with self.connect() as connection:
            connection.execute("INSERT OR REPLACE INTO collector_health VALUES (?,?,?)",(name,received_at,encoded))

    def record_many(self, entries):
        """One durable transaction for a response/fixture's actual envelopes.

        First receipt remains immutable. Conflicting data aborts the entire
        batch; this does not permit historical clock reconstruction.
        """
        encoded = []
        for kind,symbol,event,received,payload in entries:
            _validate_source_payload(kind,symbol,event,received,payload)
            encoded.append((kind,symbol,event,received,json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False)))
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for kind,symbol,event,received,payload in encoded:
                prior = db.execute("SELECT payload FROM market_evidence WHERE kind=? AND symbol=? AND event_time=?",(kind,symbol,event)).fetchone()
                if prior:
                    if prior[0] != payload: raise RuntimeError("SOURCE_REVISION_REQUIRES_RECONCILIATION")
                else: db.execute("INSERT INTO market_evidence VALUES (?,?,?,?,?)",(kind,symbol,event,received,payload))

    def status(self,name):
        with self.connect() as connection:
            row=connection.execute("SELECT updated_at,payload FROM collector_health WHERE name=?",(name,)).fetchone()
        if not row:
            return None
        payload=json.loads(row[1])
        if isinstance(payload,dict) and (name.startswith('quote:') or name.startswith('depth:')):
            kind,symbol=name.split(':',1)
            try:
                source_bytes=json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
                source_hash=hashlib.sha256(source_bytes).hexdigest()
                identity_bytes=json.dumps({'schema_version':'reference_market_quote_source_v1',
                    'kind':kind,'symbol':symbol,'payload_sha256':source_hash},sort_keys=True,
                    separators=(',',':'),allow_nan=False).encode('utf-8')
            except (TypeError, ValueError):
                # Preserve the old status-reader behavior for malformed but
                # JSON-decodable health payloads; quote validation will fail
                # closed instead of making the collector status endpoint fail.
                pass
            else:
                payload=dict(payload,_source_evidence={
                    'snapshot_id':'reference-market-v1:'+hashlib.sha256(identity_bytes).hexdigest(),
                    'payload_sha256':source_hash,'source_kind':'REFERENCE_MARKET_STORE',
                    'source_type':kind,'payload':payload,
                })
        return dict(updated_at=row[0],payload=payload)

    def commit_flow(self,symbol,received_at,state,completed):
        """The aggregate cursor and its completed bars share one durable commit."""
        encode=lambda value: json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)
        with self.connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            for bar in completed:
                if not isinstance(bar,Mapping):
                    raise ValueError("SOURCE_PAYLOAD_MAPPING_REQUIRED")
                if "bar_open" not in bar:
                    raise ValueError("SOURCE_BAR_OPEN_MISSING")
                _validate_source_payload("flow_1h",symbol,bar["bar_open"],received_at,bar)
                encoded=encode(bar)
                key=("flow_1h",symbol,bar["bar_open"])
                old=connection.execute("SELECT payload FROM market_evidence WHERE kind=? AND symbol=? AND event_time=?",key).fetchone()
                if old and old[0]!=encoded:
                    raise RuntimeError("SOURCE_REVISION_REQUIRES_RECONCILIATION")
                if not old:
                    connection.execute("INSERT INTO market_evidence VALUES (?,?,?,?,?)",(*key,received_at,encoded))
            connection.execute("INSERT OR REPLACE INTO collector_health VALUES (?,?,?)",
                               ("flow_state:"+symbol,received_at,encode(state)))

    def read(self,kind,symbol,*,since):
        with self.connect() as connection:
            rows=connection.execute("SELECT event_time,first_received_at,payload FROM market_evidence WHERE kind=? AND symbol=? AND event_time>=? ORDER BY event_time",
                                    (kind,symbol,since)).fetchall()
        return [dict(event_time=time,first_received_at=received,payload=json.loads(payload)) for time,received,payload in rows]

    def record_rule_book(self, symbol, *, exchange_at, received_at, mark_at, mark_price, bids, asks):
        """Append a real full/top-book snapshot plus already-received mark.

        A top-only book is conservatively capacity-limited to its one level;
        no missing deeper liquidity or exchange clock is invented.
        """
        from research.execution.event_contract import validate_capture, SCHEMA, stamp
        when = stamp(received_at)
        row = dict(sequence=0,exchange_at=exchange_at,available_at=when.isoformat(),mark_at=mark_at,
            mark_price=mark_price,bids=bids,asks=asks)
        validate_capture(dict(schema_version=SCHEMA,start=when.floor('h').isoformat(),
            end=(when.floor('h')+timedelta(hours=1)).isoformat(),streams={symbol:[row]}), [symbol],
            when.floor('h'),when.floor('h')+timedelta(hours=1), dict(latency_ms=0,entry_ttl_ms=60000,exit_ttl_ms=60000,
                max_quote_age_ms=2000,max_mark_age_ms=2000,max_observation_gap_ms=2000,liquidation_fee_bps=0.))
        with self.connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            old=connection.execute("SELECT payload FROM market_evidence WHERE kind='rule_book' AND symbol=? ORDER BY event_time DESC LIMIT 1",(symbol,)).fetchone()
            if old:
                prior=json.loads(old[0])
                if when <= stamp(prior['available_at']): raise ValueError('rule book receipt must advance monotonically')
                row['sequence']=prior['sequence']+1
            connection.execute('INSERT INTO market_evidence VALUES (?,?,?,?,?)',('rule_book',symbol,when.isoformat(),when.isoformat(),json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)))

    def snapshot(self, destination):
        from .durable_storage import freeze_sqlite
        return freeze_sqlite(self.path,destination)
