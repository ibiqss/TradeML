"""Durable closed-candle observations, never invented historical receipts.

The raw bytes and first receipt of each revision survive process restarts.
Corrections append; identical refreshes never rewrite an earlier receipt.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
from contextlib import contextmanager

import pandas as pd


class CandleObservationStore:
    def __init__(self, directory, symbol, timeframe):
        self.directory = Path(directory).absolute()
        for path in (self.directory, *self.directory.parents):
            if path.is_symlink() or (path.exists() and getattr(path, "is_junction", lambda: False)()):
                raise ValueError("observation store cannot follow a reparse path")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "closed_candle_observations.sqlite3"
        if self.path.is_symlink() or (self.path.exists() and getattr(self.path, "is_junction", lambda: False)()):
            raise ValueError("observation database cannot be a reparse path")
        self.symbol, self.timeframe = symbol, timeframe
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS observations (symbol TEXT NOT NULL, timeframe TEXT NOT NULL, bar_open TEXT NOT NULL, revision INTEGER NOT NULL, available_at TEXT NOT NULL, source_hash TEXT NOT NULL, raw_json TEXT NOT NULL, PRIMARY KEY(symbol,timeframe,bar_open,revision))")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _record(row):
        return dict(bar_open=row[0], revision=row[1], available_at=row[2], source_hash=row[3])

    def latest(self):
        with self._connect() as db:
            rows = db.execute("SELECT bar_open, revision, available_at, source_hash, raw_json FROM observations WHERE symbol=? AND timeframe=? ORDER BY bar_open, revision", (self.symbol, self.timeframe)).fetchall()
        result = {}
        for row in rows:
            # A stored receipt must remain bound to its raw snapshot even if
            # the database is damaged/tampered after a restart.
            if hashlib.sha256(row[4].encode()).hexdigest() != row[3]:
                raise ValueError("persisted candle observation hash mismatch")
            result[row[0]] = self._record(row)
        return result

    def observe(self, bar_open, values, available_at, duration):
        return self.observe_many([(bar_open, values, available_at)], duration)[0]

    def observe_many(self, observations, duration):
        """One durable transaction for an actual REST/WS receive batch."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return [self._observe(db, opened, values, received, duration) for opened,values,received in observations]

    def snapshot(self, destination):
        """Publish a committed, non-overwriting research input; never pin the live DB."""
        target = Path(destination).absolute()
        for path in (target, *target.parents):
            if path.is_symlink() or (path.exists() and getattr(path, "is_junction", lambda: False)()):
                raise ValueError("receipt snapshot cannot follow a reparse path")
        if target == self.path or target.exists():
            raise FileExistsError("receipt snapshot destination must be new")
        if not target.parent.is_dir():
            raise ValueError("receipt snapshot parent must exist")
        with tempfile.TemporaryDirectory(prefix="receipt-snapshot-", dir=target.parent) as temp:
            staged = Path(temp) / "snapshot.sqlite3"
            with self._connect() as source:
                copied = sqlite3.connect(staged)
                try:
                    source.backup(copied)
                finally:
                    copied.close()
            with staged.open("r+b") as stream:
                os.fsync(stream.fileno())
            # Same-volume link is atomic and fails if a competing publisher won.
            os.link(staged, target)
        return target

    def _observe(self, db, bar_open, values, available_at, duration):
        opened, received = pd.Timestamp(bar_open), pd.Timestamp(available_at)
        if opened.tzinfo is None or received.tzinfo is None or received < opened + duration:
            raise ValueError("closed observation requires aware actual post-close receipt")
        if len(values) != 5 or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ValueError("observation requires finite raw OHLCV")
        raw = json.dumps([float(v) for v in values], separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(raw.encode()).hexdigest()
        key = opened.tz_convert("UTC").isoformat()
        previous = db.execute("SELECT bar_open,revision,available_at,source_hash,raw_json FROM observations WHERE symbol=? AND timeframe=? AND bar_open=? ORDER BY revision DESC LIMIT 1", (self.symbol, self.timeframe, key)).fetchone()
        if previous is not None and hashlib.sha256(previous[4].encode()).hexdigest() != previous[3]:
            raise ValueError("persisted candle observation hash mismatch")
        if previous is not None and previous[3] == digest:
            return self._record(previous)
        if previous is not None and received < pd.Timestamp(previous[2]):
            raise ValueError("observation correction receipt moved backwards")
        revision = 0 if previous is None else previous[1] + 1
        clock = received.tz_convert("UTC").isoformat()
        db.execute("INSERT INTO observations VALUES (?,?,?,?,?,?,?)", (self.symbol, self.timeframe, key, revision, clock, digest, raw))
        return dict(bar_open=key, revision=revision, available_at=clock, source_hash=digest)
